"""T10: count PlantVillage, match colour to segmented files, and attach leaf ids.

Run from the project root:  python code/scripts/t10_plantvillage.py
Needs the repo cloned to data/raw/plantvillage
(git clone --depth 1 https://github.com/spMohanty/PlantVillage-Dataset data/raw/plantvillage).
Writes results/tables/t10_plantvillage_counts.csv and
data/processed/plantvillage_index.csv (one row per colour image).

File names look like <uuid>___<source name>.JPG (colour) and
<uuid>___<source name>_final_masked.jpg (segmented). The leaf maps list the
source name, so images are keyed on it, lower-cased and without extension,
the same way the repo's leaf_grouping/aggregate_map.py does.

Two naming quirks, found 18 Oct 2026 and handled below:
- Corn_(maize)___Common_rust_ colour files have no <uuid>___ prefix, so their
  segmented files cannot be matched on uuid; they are matched on source name.
- Tomato___Target_Spot's leaf map lists "Com.G_FL n" while the images are named
  "Com.G_TgS_FL n"; the "_tgs" is dropped before matching (all 1,404 then match).
"""
import csv
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PV = ROOT / "data/raw/plantvillage"
LEAFMAPS = PV / "leaf_grouping/filtered_leafmaps"
OUT_COUNTS = ROOT / "results/tables/t10_plantvillage_counts.csv"
OUT_INDEX = ROOT / "data/processed/plantvillage_index.csv"
MASK_SUFFIX = "_final_masked"


def source_key(path, suffix=""):
    stem = path.stem
    if suffix and stem.endswith(suffix):
        stem = stem[: -len(suffix)]
    return stem.split("___", 1)[-1].lower().strip().replace("com.g_tgs_fl", "com.g_fl")


def list_images(variant, suffix=""):
    rows = []
    for cdir in sorted((PV / "raw" / variant).iterdir()):
        for p in sorted(cdir.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                rows.append({"class": cdir.name, "file": p.name,
                             "uuid": p.name.split("___", 1)[0] if "___" in p.name else "",
                             "key": source_key(p, suffix)})
    return pd.DataFrame(rows)


color = list_images("color")
seg = list_images("segmented", MASK_SUFFIX)

# Colour <-> segmented: match on (class, uuid, source name), then match the
# leftovers (e.g. colour files with no uuid) on (class, source name) alone.
m = color.merge(seg, on=["class", "uuid", "key"], how="outer",
                suffixes=("_color", "_seg"), indicator=True)
left = m[m._merge == "left_only"][["class", "uuid", "key", "file_color"]]
right = m[m._merge == "right_only"][["class", "key", "file_seg"]]
second = left.merge(right, on=["class", "key"], how="outer", indicator=True)
assert not second.duplicated(["class", "key"]).any(), "ambiguous second-pass match"
m = pd.concat([m[m._merge == "both"], second], ignore_index=True)

# Leaf maps: one CSV per class; the CSV name is the class folder except where noted.
leaf_rows = []
for f in sorted(LEAFMAPS.glob("*.csv")):
    with open(f, newline="") as fh:
        for r in csv.DictReader(fh):
            leaf_rows.append({"leafmap": f.stem,
                              "key": r["File Name"].rsplit(".", 1)[0].lower().strip(),
                              "leaf": r["Leaf #"]})
leaf = pd.DataFrame(leaf_rows)

# Assign each leaf map to the class folder whose images it overlaps most.
overlap = leaf.merge(color[["class", "key"]], on="key").groupby(["leafmap", "class"]).size()
best = overlap.groupby(level=0).idxmax().map(lambda t: t[1])
leaf["class"] = leaf.leafmap.map(best)
for lm, cls in best.items():
    if lm != cls:
        print(f"leaf map '{lm}' matches class folder '{cls}'")

leaf_ids = (leaf.drop_duplicates(["class", "key"])
            .assign(group_id=lambda d: d["class"] + ":::" + d.leaf)[["class", "key", "group_id"]])
index = color.merge(leaf_ids, on=["class", "key"], how="left")
index = index.merge(m[m._merge == "both"][["class", "file_color", "file_seg"]]
                    .rename(columns={"file_color": "file"}), on=["class", "file"], how="left")
OUT_INDEX.parent.mkdir(parents=True, exist_ok=True)
index.to_csv(OUT_INDEX, index=False)

mapped_classes = sorted(set(best.values))
in_mapped = index["class"].isin(mapped_classes)
rows = [
    ("classes (colour)", color["class"].nunique()),
    ("images colour", len(color)),
    ("images segmented", len(seg)),
    ("colour images with exactly one segmented match", int((m._merge == "both").sum())),
    ("colour images without a segmented file", int((m._merge == "left_only").sum())),
    ("segmented images without a colour file", int((m._merge == "right_only").sum())),
    ("duplicate (class, source name) keys in colour", int(color.duplicated(["class", "key"]).sum())),
    ("leaf-map CSVs", leaf.leafmap.nunique()),
    ("leaf-mapped classes", len(mapped_classes)),
    ("images in leaf-mapped classes", int(in_mapped.sum())),
    ("  of which have a leaf id", int(index.group_id.notna().sum())),
    ("  of which have no leaf id", int((in_mapped & index.group_id.isna()).sum())),
    ("distinct leaves", index.group_id.nunique()),
    ("leaf-map rows that match no image", int(len(leaf) - leaf.merge(color[["class", "key"]], on=["class", "key"]).shape[0])),
    ("source names listed under more than one leaf in a map", int(leaf.duplicated(["class", "key"]).sum())),
]
out = pd.DataFrame(rows, columns=["quantity", "count"])
out.to_csv(OUT_COUNTS, index=False)
print(out.to_string(index=False))
print("\nclasses with no leaf map:", sorted(set(color["class"]) - set(mapped_classes)))

"""T11: one loader per dataset, all returning the same table.

Every loader returns a pandas DataFrame with one row per image and at least:

    dataset   short name, e.g. "cifar10"
    path      where the image lives, relative to the data root (see below)
    label     integer class, 0..K-1
    class     class name
    split     "train" / "test", "fold1".."fold5" for figshare, "all" for PlantVillage
    group_id  images that must stay on the same side of a split share an id

Rules every loader keeps, because later tasks depend on them:
- Row order is fixed (sorted explicitly, never left to the file system), so a
  cached embedding array from T13 lines up with the table by row number, on the
  laptop and on Colab alike.
- Paths are relative to the data root, which is <project>/data unless the
  LEAKAGE_DATA_ROOT environment variable (or the root argument) says otherwise,
  e.g. a Google Drive folder on Colab.
- group_id is global across splits: a group with members in train and in test
  is exactly what a leak is. Placeholder ids are prefixed with the dataset and
  split so they never collide.

Where group ids come from:
- PlantVillage: the leaf (T10). Images without a leaf id are dropped by default
  (decided 18 Oct 2026), and with them the 7 classes that have no leaf map.
- figshare: the patient ID (T09).
- CIFAR-10 and brain MRI: twin clusters, which T12 computes. Until then every
  image is its own group; pass T12's cluster map in with with_groups().
  ciFAIR's human-labelled duplicates sit in a separate column,
  cifair_component, because T19 scores the twin search against them;
  merge_groups() folds them into the twin groups (CIFAR-10 configs, from T19).
"""
import os
import pickle
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
COLUMNS = ["dataset", "path", "label", "class", "split", "group_id"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
CIFAR_DIR = "raw/cifar10/cifar-10-batches-py"
CIFAR_TRAIN_BATCHES = [f"data_batch_{i}" for i in range(1, 6)]
BRAIN_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
BRAIN_SPLITS = {"Training": "train", "Testing": "test"}
FIGSHARE_DIR = "raw/figshare_brain_tumor"
FIGSHARE_CLASSES = {1: "meningioma", 2: "glioma", 3: "pituitary"}
PLANTVILLAGE_DIR = "raw/plantvillage/raw"


def resolve_root(root=None):
    """The data root: the argument, else $LEAKAGE_DATA_ROOT, else <project>/data."""
    if root is not None:
        return Path(root)
    return Path(os.environ.get("LEAKAGE_DATA_ROOT", PROJECT / "data"))


def read_image(path, root=None):
    """Any loader's path as a PIL image (RGB for colour sources, L for figshare)."""
    from PIL import Image

    root = resolve_root(root)
    if "#" in path:  # CIFAR-10: "<batch file>#<row>"
        batch, row = path.rsplit("#", 1)
        flat = _unpickle(root / batch)[b"data"][int(row)]
        return Image.fromarray(flat.reshape(3, 32, 32).transpose(1, 2, 0))
    if path.endswith(".mat"):
        return Image.fromarray(read_figshare_image(path, root))
    with Image.open(root / path) as im:
        im.load()
        return im


def with_groups(df, groups):
    """Replace placeholder group ids with a cluster map {path: group id}, e.g. from T12.

    Images missing from the map keep their own placeholder id.
    """
    out = df.copy()
    mapped = out.path.map(groups)
    out["group_id"] = mapped.where(mapped.notna(), out.group_id).astype(str)
    return out


def merge_groups(df, column):
    """Join groups that share a non-empty value of `column` (e.g. cifair_component).

    Two images end up in one group if a chain of shared group ids or shared
    column values links them. Merged groups get the id "<dataset>:merged:<n>";
    images untouched by the column keep their group id.
    """
    out = df.reset_index(drop=True).copy()
    edges = []
    for key in ("group_id", column):
        vals = out[key].astype(str)
        vals = vals[vals != ""]
        first = pd.Series(vals.index, index=vals.index).groupby(vals.to_numpy()).transform("min")
        edges += [(int(a), int(b)) for a, b in zip(first, first.index) if a != b]
    comp = np.asarray(_components(edges, len(out)))
    touched = np.zeros(len(out), bool)
    touched[comp[(out[column].astype(str) != "").to_numpy()]] = True
    touched = touched[comp]
    out.loc[touched, "group_id"] = [f"{out.dataset.iloc[0]}:merged:{c}" for c in comp[touched]]
    out.index = df.index
    return out


def _finish(df, dataset, extra=()):
    df = df.reset_index(drop=True)
    df.insert(0, "dataset", dataset)
    return df[COLUMNS + list(extra)]


def _components(edges, n_nodes):
    """Connected components of an undirected graph on nodes 0..n_nodes-1 (union-find).

    Each node gets the smallest node id in its component.
    """
    parent = list(range(n_nodes))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return [find(a) for a in range(n_nodes)]


# CIFAR-10 -------------------------------------------------------------------

def load_cifar10(root=None):
    """CIFAR-10 from the original Toronto pickles: 50,000 train rows, then 10,000 test.

    Row i of a split is image i of that split in the original batch order
    (data_batch_1..5, then test_batch), which is the order ciFAIR's TrainID and
    TestID count in; the `index` column holds that number. path is
    "<batch file>#<row in batch>"; read the pixels with read_cifar10_images().
    """
    root = resolve_root(root)
    names = [n.decode() for n in _unpickle(root / CIFAR_DIR / "batches.meta")[b"label_names"]]
    rows = []
    for split, batches in [("train", CIFAR_TRAIN_BATCHES), ("test", ["test_batch"])]:
        index = 0
        for b in batches:
            for r, label in enumerate(_unpickle(root / CIFAR_DIR / b)[b"labels"]):
                rows.append((f"{CIFAR_DIR}/{b}#{r}", label, split, index))
                index += 1
    df = pd.DataFrame(rows, columns=["path", "label", "split", "index"])
    df["class"] = df.label.map(dict(enumerate(names)))
    df["group_id"] = "cifar10:" + df.split + ":" + df["index"].astype(str)
    df["cifair_component"] = _cifair_components(root, df)
    return _finish(df, "cifar10", ["index", "cifair_component"])


def _cifair_components(root, df):
    """ciFAIR's test->train and test->test pairs, as connected components.

    "cifair:<n>" for images in a component, "" for the rest. Components rather
    than pairs, because some training images pair with more than one test image.
    """
    meta = root / "external/cifair/meta"
    n_train = int((df.split == "train").sum())
    pairs = pd.read_csv(meta / "duplicates_cifar10.csv")
    within = pd.read_csv(meta / "duplicates_cifar10_test.csv")
    # Graph nodes: train image i is node i, test image j is node n_train + j,
    # which is also the image's row number in df.
    edges = [(n_train + t, tr) for t, tr in zip(pairs.TestID, pairs.TrainID)]
    edges += [(n_train + a, n_train + b) for a, b in zip(within.TestID, within.TrainID)]
    comp = _components(edges, len(df))
    in_pair = {n for e in edges for n in e}
    return [f"cifair:{comp[n]}" if n in in_pair else "" for n in range(len(df))]


def read_cifar10_images(split, root=None):
    """Every image of a split as uint8 N x 32 x 32 x 3, in load_cifar10() row order."""
    cdir = resolve_root(root) / CIFAR_DIR
    batches = CIFAR_TRAIN_BATCHES if split == "train" else ["test_batch"]
    data = np.concatenate([_unpickle(cdir / b)[b"data"] for b in batches])
    return data.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)


@lru_cache(maxsize=8)  # the six CIFAR batches, so read_image() opens each file once
def _unpickle(path):
    with open(path, "rb") as f:
        return pickle.load(f, encoding="bytes")


# Brain-tumour MRI (Nickparvar, Kaggle) --------------------------------------

def load_brain_mri(version=2, root=None):
    """Nickparvar's Brain Tumor MRI Dataset, official Training / Testing split.

    version 2 (5,600 / 1,600) is the split the anchor's Table I reports and the
    one T18 uses; version 1 (5,712 / 1,311) stays loadable. Group ids are
    placeholders until T12's twin clusters are attached with with_groups().
    """
    root = resolve_root(root)
    rows = []
    for folder, split in BRAIN_SPLITS.items():
        for label, cls in enumerate(BRAIN_CLASSES):
            cdir = root / f"raw/brain_mri_kaggle/v{version}" / folder / cls
            for p in cdir.iterdir():
                if p.suffix.lower() in IMAGE_EXTS:
                    rows.append((str(p.relative_to(root)), label, cls, split))
    df = pd.DataFrame(rows, columns=["path", "label", "class", "split"])
    df = df.sort_values(["split", "label", "path"], ascending=[False, True, True])
    df["group_id"] = f"brain_mri_v{version}:" + df.path
    return _finish(df, f"brain_mri_v{version}")


def brain_mri_patients(df):
    """The figshare patient of each brain-MRI v2 row, as traced at T21; "" where none was found.

    T21 (code/scripts/t21_extra_checks.py) matched every Kaggle tumour image to
    its most similar figshare slice; a match at NCC >= 0.98 with the same class
    gives the image that slice's patient. The table it wrote,
    results/tables/t21_figshare_match.csv, is committed, so every machine
    reads the same patients. Tumour-free images have no figshare source.
    """
    t = pd.read_csv(PROJECT / "results/tables/t21_figshare_match.csv", dtype={"pid": str},
                    keep_default_na=False)
    assert t.path.is_unique, "a path appears twice in the T21 table"
    traced = t[t.traceable.astype(str) == "True"]
    pid = dict(zip(traced.path, "figshare:" + traced.pid))
    out = df.path.map(pid).fillna("")
    assert set(df.path[df["class"] != "notumor"]) <= set(t.path), "T21's table does not cover these rows"
    return out


# figshare brain tumour (Cheng et al.) ---------------------------------------

def load_figshare(root=None):
    """figshare's 3,064 slices, grouped by patient, split by the official 5 folds.

    Needs data/processed/figshare_pid_map.csv from T09 (code/scripts/t09_figshare_pid.py).
    split is "fold1".."fold5" from cvind.mat; entry i-1 of cvind belongs to i.mat.
    The official folds are patient-disjoint: no patient appears in two folds
    (checked 18 Oct 2026).
    Read pixels with read_figshare_image().
    """
    root = resolve_root(root)
    pid = pd.read_csv(root / "processed/figshare_pid_map.csv", dtype={"pid": str})
    with h5py.File(root / FIGSHARE_DIR / "cvind.mat", "r") as f:
        folds = np.asarray(f["cvind"]).ravel().astype(int)
    assert len(folds) == len(pid) == pid["index"].max(), "cvind and the PID map disagree"
    df = pid.sort_values("index")
    mats = {p.name: p for p in (root / FIGSHARE_DIR / "extracted").rglob("*.mat")}
    df["path"] = [str(mats[f].relative_to(root)) for f in df.file]
    df["label"] = df.label - 1  # figshare counts classes from 1
    df["split"] = ["fold%d" % folds[i - 1] for i in df["index"]]
    df["group_id"] = "figshare:" + df.pid
    return _finish(df, "figshare", ["index", "pid"])


def read_figshare_image(path, root=None):
    """One slice as a 2-D uint8 array, min-max scaled as figshare's README does.

    h5py returns MATLAB's column-major arrays transposed, so .T restores them.
    """
    with h5py.File(resolve_root(root) / path, "r") as f:
        im = np.asarray(f["cjdata"]["image"], dtype=np.float64).T
    lo, hi = im.min(), im.max()
    return np.round(255 * (im - lo) / max(hi - lo, 1e-12)).astype(np.uint8)


# PlantVillage ----------------------------------------------------------------

def load_plantvillage(variant="color", unmapped="drop", root=None):
    """PlantVillage, colour or segmented, grouped by leaf.

    Needs data/processed/plantvillage_index.csv from T10 (code/scripts/t10_plantvillage.py).
    unmapped="drop" (the default, decided 18 Oct 2026) keeps only images with a
    leaf id: 42,515 images, 7,946 leaves, 31 classes. unmapped="own_group" keeps
    all 54,305 and gives each image without a leaf id its own group.
    The colour and segmented tables have the same rows in the same order and the
    same group ids, so the E2b pairs stay matched. There is no official split
    (split is "all"); split by group_id.
    """
    if variant not in {"color", "segmented"}:
        raise ValueError(f"variant must be 'color' or 'segmented', not {variant!r}")
    if unmapped not in {"drop", "own_group"}:
        raise ValueError(f"unmapped must be 'drop' or 'own_group', not {unmapped!r}")
    root = resolve_root(root)
    df = pd.read_csv(root / "processed/plantvillage_index.csv")
    if unmapped == "drop":
        df = df[df.group_id.notna()]
    else:
        own = "plantvillage:" + df["class"] + ":::" + df.file
        df = df.assign(group_id=df.group_id.where(df.group_id.notna(), own))
    df = df.sort_values(["class", "file"])
    classes = sorted(df["class"].unique())
    df["label"] = df["class"].map({c: i for i, c in enumerate(classes)})
    name = df.file if variant == "color" else df.file_seg
    assert name.notna().all(), f"some images have no {variant} file"
    df["path"] = PLANTVILLAGE_DIR + "/" + variant + "/" + df["class"] + "/" + name
    df["split"] = "all"
    return _finish(df, f"plantvillage_{variant}")

"""T11: the loaders reproduce the counts found in T07 to T10.

Run from the project root:  .venv/bin/python -m pytest code/tests
Tests for a dataset are skipped when its files are not on this machine.
"""
import numpy as np
import pandas as pd
import pytest

from leakage import data

ROOT = data.resolve_root()


def needs(*paths):
    missing = [p for p in paths if not (ROOT / p).exists()]
    return pytest.mark.skipif(bool(missing), reason=f"missing {missing}")


def check_common(df):
    assert list(df.columns[:6]) == data.COLUMNS
    assert df.path.is_unique
    assert not df.path.str.startswith("/").any(), "paths must be relative to the data root"
    assert df.label.min() == 0 and df.label.max() == df["class"].nunique() - 1
    assert df.groupby("class").label.nunique().eq(1).all()
    assert df.group_id.notna().all()


@needs(data.CIFAR_DIR, "external/cifair/meta")
def test_cifar10():
    df = data.load_cifar10()
    check_common(df)
    assert df.split.value_counts().to_dict() == {"train": 50000, "test": 10000}
    assert (df.groupby("class").size() == 6000).all()
    for split, n in [("train", 50000), ("test", 10000)]:
        assert (df[df.split == split]["index"] == np.arange(n)).all()
    # Every ciFAIR pair lands in one component.
    pairs = pd.read_csv(ROOT / "external/cifair/meta/duplicates_cifar10.csv")
    assert len(pairs) == 286
    comp = df.set_index(["split", "index"]).cifair_component
    for t, tr in zip(pairs.TestID, pairs.TrainID):
        assert comp["test", t] != "" and comp["test", t] == comp["train", tr]


@needs(data.CIFAR_DIR, "external/cifair/meta")  # load_cifar10 reads ciFAIR's lists too
def test_cifar10_pixels_match_labels():
    """Pixels and labels come out in the same order torchvision reads them."""
    torchvision = pytest.importorskip("torchvision")
    test = data.read_cifar10_images("test")
    assert test.shape == (10000, 32, 32, 3) and test.dtype == np.uint8
    tv = torchvision.datasets.CIFAR10(ROOT / "raw/cifar10", train=False, download=False)
    assert (tv.data == test).all()
    assert (np.array(tv.targets) == data.load_cifar10().query("split == 'test'").label).all()


@pytest.mark.parametrize("version,train,test", [
    (1, {"glioma": 1321, "meningioma": 1339, "notumor": 1595, "pituitary": 1457},
        {"glioma": 300, "meningioma": 306, "notumor": 405, "pituitary": 300}),
    (2, dict.fromkeys(data.BRAIN_CLASSES, 1400), dict.fromkeys(data.BRAIN_CLASSES, 400)),
])
def test_brain_mri(version, train, test):
    if not (ROOT / f"raw/brain_mri_kaggle/v{version}").exists():
        pytest.skip(f"brain MRI version {version} not downloaded")
    df = data.load_brain_mri(version)
    check_common(df)
    for split, want in [("train", train), ("test", test)]:
        assert df[df.split == split].groupby("class").size().to_dict() == want
    assert (df.split.iloc[: sum(train.values())] == "train").all()


@needs("processed/figshare_pid_map.csv", data.FIGSHARE_DIR + "/cvind.mat")
def test_figshare():
    df = data.load_figshare()
    check_common(df)
    assert len(df) == 3064 and df.group_id.nunique() == 233
    assert df.groupby("class").size().to_dict() == {"glioma": 1426, "meningioma": 708, "pituitary": 930}
    assert df.split.value_counts().sort_index().tolist() == [542, 679, 572, 628, 643]
    assert (df.groupby("group_id").split.nunique() == 1).all(), "a patient spans two folds"
    assert (df.groupby("group_id")["class"].nunique() == 1).all()
    im = data.read_figshare_image(df.path.iloc[0])
    assert im.shape == (512, 512) and im.dtype == np.uint8


@needs("processed/plantvillage_index.csv", data.PLANTVILLAGE_DIR)
def test_plantvillage():
    color = data.load_plantvillage("color")
    seg = data.load_plantvillage("segmented")
    for df in (color, seg):
        check_common(df)
        assert len(df) == 42515 and df.group_id.nunique() == 7946 and df["class"].nunique() == 31
    # Same rows, same order, same groups: the E2b pairs stay matched.
    assert (color[["label", "group_id"]].values == seg[["label", "group_id"]].values).all()
    for df in (color.sample(20, random_state=0), seg.sample(20, random_state=0)):
        assert all((ROOT / p).exists() for p in df.path)
    full = data.load_plantvillage(unmapped="own_group")
    assert len(full) == 54305 and full["class"].nunique() == 38
    assert full.group_id.nunique() == 7946 + (54305 - 42515)


def test_with_groups():
    df = pd.DataFrame({"path": ["a", "b", "c"], "group_id": ["x:a", "x:b", "x:c"]})
    out = data.with_groups(df, {"a": "twin1", "c": "twin1"})
    assert out.group_id.tolist() == ["twin1", "x:b", "twin1"]


def test_components():
    assert data._components([(0, 2), (3, 2), (4, 5)], 6) == [0, 1, 0, 0, 4, 4]


def test_merge_groups_joins_through_either_key():
    df = pd.DataFrame({"dataset": "d", "path": list("abcdef"),
                       "group_id": ["g1", "g1", "x", "y", "z", "w"],
                       "cifair_component": ["", "c1", "c1", "", "c2", "c2"]})
    g = data.merge_groups(df, "cifair_component").group_id.tolist()
    assert g[0] == g[1] == g[2] and g[0].startswith("d:merged:")  # a~b by twin, b~c by ciFAIR
    assert g[3] == "y"  # untouched keeps its id
    assert g[4] == g[5] != g[0]

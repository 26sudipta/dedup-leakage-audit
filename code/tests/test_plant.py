"""T14: planted sets have the right sizes and labels, and the tint calibrates to within 0.02."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from leakage import plant


def toy_table(n_train=400, n_test=100, n_classes=4, seed=0):
    rng = np.random.default_rng(seed)
    rows = [{"dataset": "toy", "path": f"{s}/{i}.png", "label": int(rng.integers(n_classes)),
             "class": "", "split": s, "group_id": f"{s}:{i}"}
            for s, n in [("train", n_train), ("test", n_test)] for i in range(n)]
    df = pd.DataFrame(rows)
    df["class"] = "c" + df.label.astype(str)
    return df


def test_leak_free_base_drops_shared_groups():
    df = toy_table()
    df.loc[0, "group_id"] = df.loc[400, "group_id"]  # train 0 is a twin of test 0
    df.loc[1, "group_id"] = "free"
    base = plant.leak_free_base(df)
    assert 0 not in base.index and 1 in base.index
    assert (base.split == "test").sum() == 100 and len(base) == len(df) - 1


@pytest.mark.parametrize("mode", ["random", "easy", "hard"])
def test_select_leaks(mode):
    scores = np.linspace(0, 1, 1000)  # position k has score k/999: higher is easier
    rng = np.random.default_rng(0)
    picked = plant.select_leaks(scores, 0.10, mode, rng)
    assert len(picked) == 100 and len(set(picked)) == 100
    if mode == "easy":
        assert picked.min() >= 800
    if mode == "hard":
        assert picked.max() < 200
    with pytest.raises(ValueError):
        plant.select_leaks(scores, 0.25, "easy", rng)  # 250 > a fifth of 1,000


def test_plan_copies_sizes_labels_and_controls():
    base = toy_table()
    test_rows = base.index[base.split == "test"][:30]
    leaks, controls = plant.plan_copies(base, test_rows, np.random.default_rng(1))
    assert len(leaks) == len(controls) == 30
    assert (leaks.label.to_numpy() == base.loc[test_rows].label.to_numpy()).all()  # kappa = 1
    assert (leaks.source_split == "test").all() and (controls.source_split == "train").all()
    assert sorted(controls.label) == sorted(leaks.label)  # class-matched
    assert controls.source.is_unique
    assert set(leaks["transform"]) <= {"jpeg", "resize", "crop", "flip", "noise"}


def test_plan_copies_kappa_relabels():
    base = toy_table(n_train=2000, n_test=1000)
    test_rows = base.index[base.split == "test"]
    leaks, _ = plant.plan_copies(base, test_rows, np.random.default_rng(2), kappa=0.5)
    same = (leaks.label.to_numpy() == base.loc[test_rows].label.to_numpy()).mean()
    assert 0.45 < same < 0.55


def test_make_copy_is_repeatable():
    im = Image.fromarray(np.random.default_rng(0).integers(0, 256, (40, 40, 3), dtype=np.uint8))
    for t in ["jpeg", "resize", "crop", "flip", "noise"]:
        a, b = plant.make_copy(im, t, 123), plant.make_copy(im, t, 123)
        assert (np.asarray(a) == np.asarray(b)).all()


def test_tint_only_touches_the_border():
    im = Image.new("RGB", (50, 50), (100, 100, 100))
    out = np.asarray(plant.tint(im, 0, 1.0, plant.class_colours(3)))
    assert (out[25, 25] == 100).all()      # centre untouched
    assert (out[0, 0] == [255, 0, 0]).all()  # class 0 is red
    assert plant.border_mask(50, 50).mean() == pytest.approx(1 - 0.6 ** 2)


def noisy_images(n, seed):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 4, n)
    images = [Image.fromarray(rng.integers(0, 256, (24, 24, 3), dtype=np.uint8)) for _ in range(n)]
    return images, labels


@pytest.mark.parametrize("target", [0.6, 0.8, 0.95])
def test_calibration_hits_target(target):
    tr, ytr = noisy_images(800, 0)
    te, yte = noisy_images(400, 1)
    probe = plant.BorderProbe(tr, ytr, te, yte)
    alpha, acc = plant.calibrate_tint(probe, target)
    assert abs(acc - target) <= 0.02
    # The shortcut is real: re-tinting the actual pixels gives the same accuracy.
    colours = probe.colours
    real = plant.BorderProbe([plant.tint(im, y, alpha, colours) for im, y in zip(tr, ytr)], ytr,
                             [plant.tint(im, y, alpha, colours) for im, y in zip(te, yte)], yte)
    assert abs(real.accuracy(0.0) - target) <= 0.02
    assert plant.calibrate_tint(probe, None)[0] == 0.0


def test_probe_that_stops_early_is_refused(monkeypatch):
    from sklearn.linear_model import LogisticRegression
    monkeypatch.setattr(plant, "linear_probe", lambda seed=0: LogisticRegression(max_iter=1))
    x = np.random.default_rng(0).normal(size=(200, 5))
    with pytest.raises(RuntimeError, match="did not converge"):
        plant.fit_probe(x, (x[:, 0] > 0).astype(int))

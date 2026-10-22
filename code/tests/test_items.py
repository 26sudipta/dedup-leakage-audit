"""T22: copy and tint embeddings are keyed by their exact pixels, stored per config, and checked on use."""
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from leakage import embed, learners, plant, runner

Item = learners.Item


def test_item_key_names_the_pixels():
    assert embed.item_key(Item("a.png", 3)) == "a.png"
    assert embed.item_key(Item("a.png", 3, seed=7)) == "a.png"                 # no transform: seed unused
    copy = Item("a.png", 3, transform="jpeg", seed=7)
    assert embed.item_key(copy) == "a.png|jpeg|7|0.0|-1"
    assert embed.item_key(Item("a.png", 1, transform="jpeg", seed=7)) == embed.item_key(copy)  # label: same pixels
    tinted = Item("a.png", 3, tint_alpha=0.1, tint_label=3)
    assert embed.item_key(tinted) == "a.png||0|0.1|3"
    assert embed.item_key(Item("a.png", 3, tint_alpha=0.1, tint_label=2)) != embed.item_key(tinted)
    assert embed.item_key(Item("a.png", 3, tint_alpha=np.nextafter(0.1, 1), tint_label=3)) != embed.item_key(tinted)
    back = embed.item_from_key(embed.item_key(Item("x|y.png", 0, transform="crop", seed=5, tint_alpha=0.25,
                                                   tint_label=4)))
    assert (back.path, back.transform, back.seed, back.tint_alpha, back.tint_label) == ("x|y.png", "crop", 5, 0.25, 4)


def test_item_from_key_rebuilds_identical_pixels(tmp_path):
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)).save(tmp_path / "a.png")
    colours = plant.class_colours(5)
    for it in [Item("a.png", 2, transform=t, seed=11, tint_alpha=a, tint_label=2)
               for t in ("", "jpeg", "resize", "crop", "flip", "noise") for a in (0.0, 0.3) if t or a]:
        again = embed.item_from_key(embed.item_key(it))
        ds = learners.ImageItems([it, again], tf=np.asarray, colours=colours, root=tmp_path)
        assert np.array_equal(ds[0][0], ds[1][0]), it


def test_item_store_round_trip_and_refusals(tmp_path):
    path = tmp_path / "toy__items_cfg.npz"
    emb = np.random.default_rng(0).normal(size=(3, embed.DIM)).astype(np.float32)
    embed.save_item_store(path, ["a|jpeg|1|0.0|-1", "b|flip|2|0.0|-1", "c||0|0.5|1"], emb, designs={"0": "x"})
    index, back, meta = embed.load_item_store(path)
    assert np.array_equal(back[index["b|flip|2|0.0|-1"]], emb[1]) and meta["designs"] == {"0": "x"}
    with pytest.raises(AssertionError, match="duplicate"):
        embed.save_item_store(path, ["a", "a", "b"], emb)
    bad = emb.copy()
    bad[0, 0] = np.nan
    with pytest.raises(AssertionError, match="non-finite"):
        embed.save_item_store(path, ["a", "b", "c"], bad)
    np.savez(path, emb=emb, keys=np.array(["a", "b", "c"]), revision="other", meta="{}")
    with pytest.raises(ValueError, match="revision"):
        embed.load_item_store(path)


# The runner side: a toy dataset with images on disk, a stand-in "model" -----------

def toy_dataset(root, n_train=120, n_test=40):
    rng = np.random.default_rng(0)
    rows = []
    for split, n in (("train", n_train), ("test", n_test)):
        for i in range(n):
            y = int(rng.integers(3))
            p = f"{split}/{i}.png"
            (root / split).mkdir(parents=True, exist_ok=True)
            px = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
            px[5:11, 5:11, y] = 255  # class signal in the centre only, so the border alone says little
            Image.fromarray(px).save(root / p)
            rows.append({"dataset": "toy", "path": p, "label": y, "class": f"c{y}", "split": split,
                         "group_id": f"{split}:{i}"})
    return pd.DataFrame(rows)


def fake_embed(images):
    """A deterministic 'embedding' of images: their 384 first resized pixel values."""
    out = [np.asarray(im.convert("RGB").resize((16, 8)), np.float32).ravel()[: embed.DIM] / 255 for im in images]
    return np.stack(out) if out else np.zeros((0, embed.DIM), np.float32)


@pytest.fixture
def toy(tmp_path, monkeypatch):
    monkeypatch.setenv("LEAKAGE_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("LEAKAGE_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setattr(runner, "git_state", lambda: ("abc1234", False))
    root = tmp_path / "data"
    df = toy_dataset(root)
    monkeypatch.setitem(runner.LOADERS, "toy", lambda: df)
    plain = fake_embed(Image.open(root / p) for p in df.path)
    out = embed.cache_path("toy")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, emb=plain, paths=np.asarray(df.path, dtype=str), revision=embed.REVISION)
    monkeypatch.setattr(runner.Embeddings, "_embed", lambda self, images: fake_embed(images))
    monkeypatch.setattr(runner.plant, "fit_probe", lambda x, y, seed=0: plant.linear_probe(seed).fit(x, y))
    cfg = {"name": "toy_cfg", "experiment": "E1", "dataset": "toy", "design": "planted", "condition": "r",
           "difficulty": "random", "dose": 0.1, "learners": ["1nn", "linear"], "seeds": [0, 1]}
    return cfg, df, root


def build_store(cfg):
    """What t22_embed_items.py does, with the stand-in model."""
    items, digests, alpha, acc, colours = runner.variant_items(cfg)
    keys = list(items)
    ds = learners.ImageItems([items[k] for k in keys], tf=lambda im: im, colours=colours)
    emb = fake_embed(ds[k][0] for k in range(len(keys)))
    embed.save_item_store(embed.item_store_path(cfg["dataset"], cfg["name"]), keys, emb,
                          designs=digests, tint_alpha=alpha, colours=colours.tolist())
    return items, digests


def test_variant_items_lists_every_copy_once(toy):
    cfg, df, _ = toy
    items, digests = build_store(cfg)
    assert set(digests) == {"0", "1"}
    assert all(it.transform and it.tint_alpha == 0 for it in items.values())
    # 4 test images leaked per replicate -> 4 leak copies + 4 control copies, 2 replicates
    assert len(items) == 2 * 2 * 4


def test_run_reads_the_store_and_matches_computing(toy, tmp_path):
    cfg, df, _ = toy
    with pytest.raises(RuntimeError, match="no embedding"):
        runner.run(cfg)  # no store yet and no computing on a real run
    build_store(cfg)
    stored = [json.loads(p.read_text()) for p in runner.run(cfg)]
    # The same replicates with every copy embedded on the spot give the same predictions.
    computed = runner.Embeddings(df, "toy", compute=True)
    for rec in stored:
        d = runner.DESIGNS["planted"](df, cfg, rec["seed"], computed)
        for m in ("plus", "minus"):
            x = computed.items(runner.model_items(d, m))
            xt = computed.items(runner.items_for(d["test"]))
            y = np.array([it.label for it in runner.model_items(d, m)])
            want = learners.one_nn(x, y, xt) if rec["learner"] == "1nn" else learners.linear_probe(x, y, xt, seed=rec["seed"])[0]
            assert rec["pred"][m] == want.tolist()
        assert rec["item_store"]["file"] == "toy__items_toy_cfg.npz"


def test_run_refuses_a_store_made_for_another_design(toy):
    cfg, df, _ = toy
    build_store(cfg)
    path = embed.item_store_path("toy", cfg["name"])
    index, emb, meta = embed.load_item_store(path)
    meta["designs"]["1"] = "0" * 40  # as if replicate 1 had been embedded for another design
    embed.save_item_store(path, sorted(index, key=index.get), emb, **meta)
    with pytest.raises(ValueError, match="differs from the design"):
        runner.run(cfg)


def test_design_digest_changes_with_the_design(toy):
    cfg, df, _ = toy
    emb = runner.Embeddings(df, "toy")
    d0 = runner.DESIGNS["planted"](df, cfg, 0, emb)
    assert runner.design_digest(cfg, d0) == runner.design_digest(cfg, runner.DESIGNS["planted"](df, cfg, 0, emb))
    assert runner.design_digest(cfg, d0) != runner.design_digest(cfg, runner.DESIGNS["planted"](df, cfg, 1, emb))
    assert runner.design_digest(cfg, d0) != runner.design_digest(cfg, d0, alpha=0.1)
    assert runner.design_digest(cfg, d0) != runner.design_digest({**cfg, "dose": 0.2},
                                                                 runner.DESIGNS["planted"](df, {**cfg, "dose": 0.2}, 0, emb))


def test_fixed_tint_alpha_is_used_and_checked(toy):
    cfg, df, _ = toy
    colours = plant.class_colours(3)
    tinted = {**cfg, "tint_target": 0.9}
    alpha, acc = runner.tint_level(tinted, df, colours)                       # calibrated here
    assert abs(acc - 0.9) <= 0.02 and alpha > 0
    assert runner.tint_level({**tinted, "tint_alpha": alpha}, df, colours) == (alpha, acc)  # fixed: same answer
    with pytest.raises(ValueError, match="not 0.9"):
        runner.tint_level({**tinted, "tint_alpha": 0.0}, df, colours)
    assert runner.tint_level({**tinted, "tint_alpha": 0.0}, df, colours, full=False)[0] == 0.0  # dry runs may differ
    assert runner.tint_level(cfg, df, colours) == (0.0, None)                  # no tint key: no probe
    assert runner.tint_level({**cfg, "tint_target": None}, df, colours)[0] == 0.0


def test_tinted_store_covers_every_tinted_image(toy):
    cfg, df, _ = toy
    tinted = {**cfg, "tint_target": 0.9}
    alpha, _ = runner.tint_level(tinted, df, plant.class_colours(3))
    tinted["tint_alpha"] = alpha
    items, _ = build_store(tinted)
    n_test = int((df.split == "test").sum())
    plain_tinted = [it for it in items.values() if not it.transform]
    assert len(plain_tinted) == len(df)                     # every training and test image, tinted
    assert len(items) - len(plain_tinted) == 2 * 2 * round(0.1 * n_test)
    assert all(it.tint_alpha == alpha and it.tint_label == it.label for it in items.values())
    runner.run(tinted)  # every lookup is found


def test_difficulty_scores_are_cached_and_reused(toy, monkeypatch):
    cfg, df, root = toy
    emb = runner.Embeddings(df, "toy")
    d0 = runner.DESIGNS["planted"](df, {**cfg, "difficulty": "easy"}, 0, emb)
    (cached,) = (root / "interim/difficulty").glob("toy_s0_*.json")
    monkeypatch.setattr(runner.plant, "difficulty_scores", lambda *a, **k: 1 / 0)  # must not be called again
    d1 = runner.DESIGNS["planted"](df, {**cfg, "difficulty": "easy"}, 0, runner.Embeddings(df, "toy"))
    assert runner.design_digest(cfg, d0) == runner.design_digest(cfg, d1)
    saved = json.loads(cached.read_text())
    assert saved["meta"]["seed"] == 0 and len(saved["scores"]) == int((df.split == "test").sum())
    with pytest.raises(ZeroDivisionError):  # another seed is another file, computed afresh
        runner.DESIGNS["planted"](df, {**cfg, "difficulty": "easy"}, 1, runner.Embeddings(df, "toy"))
    runner.DESIGNS["planted"](df, {**cfg, "difficulty": "random"}, 1, runner.Embeddings(df, "toy"))  # needs none


def test_brain_mri_patients_come_from_the_t21_table():
    from leakage import data

    t = pd.read_csv(data.PROJECT / "results/tables/t21_figshare_match.csv", dtype={"pid": str},
                    keep_default_na=False)
    traced = t[t.traceable.astype(str) == "True"].head(50)
    untraced = t[t.traceable.astype(str) != "True"].head(5)
    rows = pd.concat([traced, untraced])
    df = pd.DataFrame({"dataset": "brain_mri_v2", "path": list(rows.path) + ["raw/x/notumor/a.jpg"],
                       "class": list(rows["class"]) + ["notumor"]})
    df["group_id"] = "own:" + df.path
    pid = data.brain_mri_patients(df)
    assert (pid[: len(traced)] == "figshare:" + traced.pid.to_numpy()).all()
    assert (pid[len(traced):] == "").all()
    merged = data.merge_groups(df.assign(patient=pid), "patient")
    same = traced.pid.to_numpy()
    for p in set(same):
        assert merged.group_id[: len(traced)][same == p].nunique() == 1   # one group per patient
    assert merged.group_id.iloc[-1] == "own:raw/x/notumor/a.jpg"           # untouched rows keep theirs

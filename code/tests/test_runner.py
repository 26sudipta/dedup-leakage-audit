"""T17: the designs keep f+ and f- the same size, count test-set twins as leaked, and stale runs are refused."""
import json

import numpy as np
import pandas as pd
import pytest

from leakage import runner


def table(n_train=300, n_test=100, seed=0):
    rng = np.random.default_rng(seed)
    rows = [{"dataset": "toy", "path": f"{s}/{i}.png", "label": int(rng.integers(3)), "class": "",
             "split": s, "group_id": f"{s}:{i}"} for s, n in [("train", n_train), ("test", n_test)]
            for i in range(n)]
    df = pd.DataFrame(rows)
    df["class"] = "c" + df.label.astype(str)
    return df


class FakeEmb:
    def __init__(self, df):
        self.x = {p: np.random.default_rng(i).normal(size=8) for i, p in enumerate(df.path)}

    def rows(self, paths):
        return np.stack([self.x[p] for p in paths])


def test_planted_marks_test_twins_as_leaked():
    df = table()
    test = df.index[df.split == "test"]
    df.loc[test[1:], "group_id"] = [f"pair{k // 2}" for k in range(len(test) - 1)]  # test twins in pairs
    cfg = {"dose": 0.1, "difficulty": "random"}
    d = runner.design_planted(df, cfg, 0, FakeEmb(df))
    assert d["notes"]["sources"] == 10
    leaked_groups = d["test"].group_id[d["leaked"]]
    assert leaked_groups.value_counts().max() >= 1
    assert len(leaked_groups) > 10  # a twin of each source is leaked too
    assert set(d["test"].group_id[~d["leaked"]]).isdisjoint(set(leaked_groups))
    assert len(d["extra"]["plus"]) == len(d["extra"]["minus"]) == 10


def test_random_leaks_need_no_embeddings():
    # Random leaks ignore the difficulty scores, so skipping them draws the same images (T26 pilot, 18 Oct 2026).
    from leakage import plant
    df = table()
    cfg = {"dose": 0.1, "difficulty": "random"}
    for seed in range(3):
        d = runner.design_planted(df, cfg, seed, None)
        rng = np.random.default_rng(seed)
        base = plant.leak_free_base(df)
        train, test = base[base.split == "train"], base[base.split == "test"]
        emb = FakeEmb(df)
        scores = plant.difficulty_scores(emb.rows(train.path), train.label.to_numpy(),
                                         emb.rows(test.path), test.label.to_numpy(), seed=seed)
        pos = plant.select_leaks(scores, cfg["dose"], "random", rng)
        leaks, controls = plant.plan_copies(base, test.index[pos], rng)
        assert d["extra"]["plus"].equals(leaks) and d["extra"]["minus"].equals(controls)
    with pytest.raises(AttributeError):  # easy and hard leaks still need them
        runner.design_planted(df, {"dose": 0.1, "difficulty": "easy"}, 0, None)


def test_natural_keeps_sizes_equal_with_a_shortfall():
    df = table()
    train, test = df.index[df.split == "train"], df.index[df.split == "test"]
    cls0_train = train[df.loc[train, "label"] == 0]
    # Make most class-0 training images twins of test images: fewer clean than leaking.
    for k, i in enumerate(cls0_train[: int(0.7 * len(cls0_train))]):
        df.loc[i, "group_id"] = df.loc[test[k % len(test)], "group_id"]
    d = runner.design_natural(df, {}, 0)
    assert len(d["dropped"]["plus"]) == len(d["dropped"]["minus"])
    lab = df.label
    assert sorted(lab[d["dropped"]["plus"]]) == sorted(lab[d["dropped"]["minus"]])
    assert d["notes"]["plus_shortfall_by_label"]["0"] > 0


def test_planted_group_split_is_leaf_disjoint():
    rng = np.random.default_rng(1)
    rows = [{"dataset": "toy", "path": f"{g}_{k}.png", "label": g % 3, "class": f"c{g % 3}",
             "split": "all", "group_id": f"leaf{g}"} for g in range(200) for k in range(rng.integers(1, 6))]
    df = pd.DataFrame(rows)
    d = runner.design_planted_group(df, {"test_fraction": 0.2, "dose": 0.1}, 0)
    assert set(d["train"].group_id).isdisjoint(set(d["test"].group_id))
    planted = d["extra"]["plus"]
    assert set(planted.source).isdisjoint(set(d["test"].path))          # planted images left the test set
    assert set(df.set_index("path").group_id[planted.source]) == set(d["test"].group_id[d["leaked"]])
    assert d["leaked"].sum() >= 0.1 * len(d["test"])
    assert sorted(planted.label) == sorted(d["extra"]["minus"].label)


def test_stale_run_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("LEAKAGE_RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "git_state", lambda: ("abc1234", False))
    df = table(n_train=60, n_test=20)
    monkeypatch.setattr(runner, "load_table", lambda cfg, fraction=None: df)

    class Emb(FakeEmb):
        def __init__(self, df, *a, **k):
            super().__init__(df)

        def items(self, items, colours=None):
            return np.stack([self.x[i.path] for i in items])

    monkeypatch.setattr(runner, "Embeddings", Emb)
    cfg = {"name": "toy", "experiment": "E1", "dataset": "toy", "design": "planted", "condition": "r",
           "difficulty": "random", "dose": 0.1, "learners": ["1nn"], "seeds": [0]}
    (out,) = runner.run(cfg)
    rec = json.loads(out.read_text())
    assert abs(rec["estimands"]["identity_gap"]) < 1e-12
    assert (tmp_path / "run_log.csv").read_text().count("done") == 2
    runner.run(cfg)  # same run again: reused, not retrained
    with pytest.raises(ValueError):
        runner.run({**cfg, "dose": 0.2})
    monkeypatch.setattr(runner, "code_hash", lambda: "other")  # the code changed since
    with pytest.raises(ValueError, match="other code"):
        runner.run(cfg)


def toy_runner(tmp_path, monkeypatch, df):
    """The runner on a toy table with stand-in embeddings; returns a list counting each model trained."""
    monkeypatch.setenv("LEAKAGE_RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "git_state", lambda: ("abc1234", False))
    monkeypatch.setattr(runner, "load_table", lambda cfg, fraction=None: df)

    class Emb(FakeEmb):
        def __init__(self, df, *a, **k):
            super().__init__(df)

        def items(self, items, colours=None):
            return np.stack([self.x[i.path] for i in items])

    monkeypatch.setattr(runner, "Embeddings", Emb)
    trained, fit = [], runner.fit_predict
    monkeypatch.setattr(runner, "fit_predict", lambda *a, **k: trained.append(a[0]) or fit(*a, **k))
    return trained


def test_seed_lists_do_not_change_a_replicate(tmp_path, monkeypatch):
    # P5's two cells got 18 seeds (19 Oct 2026): runs made under the old seed list are reused,
    # a run of chosen seeds keeps the whole config, and the record names its design.
    trained = toy_runner(tmp_path, monkeypatch, table(n_train=60, n_test=20))
    cfg = {"name": "toy", "experiment": "E1", "dataset": "toy", "design": "planted", "condition": "r",
           "difficulty": "random", "dose": 0.1, "learners": ["1nn"], "seeds": [0, 1]}
    (out,) = runner.run(cfg, only_seeds=[0])
    rec = json.loads(out.read_text())
    assert rec["config"] == cfg and rec["seed"] == 0 and len(rec["design_digest"]) == 40
    assert len(trained) == 2  # f+ and f-
    runner.run({**cfg, "seeds": [0, 1, 2]}, only_seeds=[0])
    assert len(trained) == 2  # reused, not retrained
    assert runner.replicate_config(cfg) == runner.replicate_config({**cfg, "seeds": [5], "ft_seeds": [7]})


def test_expected_design_is_enforced(tmp_path, monkeypatch):
    trained = toy_runner(tmp_path, monkeypatch, table(n_train=60, n_test=20))
    cfg = {"name": "toy", "experiment": "E1", "dataset": "toy", "design": "planted", "condition": "r",
           "difficulty": "random", "dose": 0.1, "learners": ["1nn"], "seeds": [0, 1]}
    with pytest.raises(ValueError, match="not the expected design"):
        runner.run(cfg, only_seeds=[1], expected_designs={"1": "0" * 40})
    with pytest.raises(ValueError, match="not the expected design"):  # a replicate with no expected design
        runner.run(cfg, only_seeds=[1], expected_designs={"0": "0" * 40})
    assert trained == []  # refused before any training
    (out,) = runner.run(cfg, only_seeds=[1])
    digest = json.loads(out.read_text())["design_digest"]
    runner.run(cfg, only_seeds=[1], expected_designs={"1": digest})
    runner.run(cfg, only_seeds=[1], fraction=0.5, expected_designs={"1": "0" * 40})  # dry runs are not checked
    assert len(trained) == 4


def test_fine_tuning_alone_needs_no_embeddings(tmp_path, monkeypatch):
    # Kaggle and Colab have no DINOv2 cache: fine-tuning reads the committed difficulty scores instead.
    from leakage import plant
    df = table()
    monkeypatch.setattr(runner, "load_table", lambda cfg, fraction=None: df)
    monkeypatch.setattr(runner, "Embeddings", lambda *a, **k: pytest.fail("embeddings were loaded"))
    monkeypatch.setattr(runner.data, "resolve_root", lambda root=None: tmp_path)
    cfg = {"name": "toy", "dataset": "toy", "design": "planted", "difficulty": "easy", "dose": 0.1,
           "learners": ["1nn", "linear", "ft_std"]}
    emb = runner.prepare(cfg, only_learners=["ft_std"])[2]
    assert isinstance(emb, runner.DifficultyCache)
    with pytest.raises(FileNotFoundError, match="committed difficulty scores"):
        runner.design_planted(df, cfg, 0, emb)
    base = plant.leak_free_base(df)
    train, test = base[base.split == "train"], base[base.split == "test"]
    path, meta = runner.difficulty_file("toy", train, test, 0)
    scores = np.random.default_rng(5).random(len(test))
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"meta": meta, "scores": scores.tolist()}))

    class Scores:
        def difficulty(self, train, test, seed):
            return scores

    d, same = runner.design_planted(df, cfg, 0, emb), runner.design_planted(df, cfg, 0, Scores())
    assert d["extra"]["plus"].equals(same["extra"]["plus"]) and (d["leaked"] == same["leaked"]).all()
    assert runner.prepare({**cfg, "difficulty": "random"}, only_learners=["ft_std"])[2] is None
    assert runner.prepare({**cfg, "design": "natural"}, only_learners=["ft_std"])[2] is None


def test_real_run_refuses_uncommitted_code(monkeypatch):
    monkeypatch.delenv("LEAKAGE_ALLOW_DIRTY", raising=False)
    monkeypatch.setattr(runner, "git_state", lambda: ("abc1234", True))
    with pytest.raises(RuntimeError, match="uncommitted"):
        runner.run({"name": "toy"})
    monkeypatch.setattr(runner, "git_state", lambda: ("unknown", False))
    with pytest.raises(RuntimeError, match="not in git"):
        runner.run({"name": "toy"})


# Guardrails added after the Phase 1-3 review (18 Oct 2026) ------------------------

def test_check_design_passes_every_design():
    df = table()
    cfg = {"design": "planted", "dose": 0.1, "difficulty": "random"}
    runner.check_design(df, runner.design_planted(df, cfg, 0, FakeEmb(df)), cfg)

    nat = table()
    train, test = nat.index[nat.split == "train"], nat.index[nat.split == "test"]
    for k, i in enumerate(train[:30]):
        nat.loc[i, "group_id"] = nat.loc[test[k], "group_id"]
    runner.check_design(nat, runner.design_natural(nat, {}, 0), {"design": "natural"})

    rng = np.random.default_rng(1)
    rows = [{"dataset": "toy", "path": f"{g}_{k}.png", "label": g % 3, "class": f"c{g % 3}",
             "split": "all", "group_id": f"leaf{g}"} for g in range(200) for k in range(rng.integers(1, 6))]
    pv = pd.DataFrame(rows)
    cfg = {"design": "planted_group", "test_fraction": 0.2, "dose": 0.1}
    runner.check_design(pv, runner.design_planted_group(pv, cfg, 0), cfg)


def test_check_design_catches_an_accidental_leak():
    df = table()
    cfg = {"design": "planted", "dose": 0.1, "difficulty": "random"}
    d = runner.design_planted(df, cfg, 0, FakeEmb(df))
    clean = d["test"][~d["leaked"]].iloc[0]
    df.loc[d["train"].index[0], "group_id"] = clean.group_id  # a training twin of a clean test image
    with pytest.raises(AssertionError, match="clean test image"):
        runner.check_design(df, d, cfg)


def test_check_design_catches_unequal_sets():
    df = table()
    cfg = {"design": "planted", "dose": 0.1, "difficulty": "random"}
    d = runner.design_planted(df, cfg, 0, FakeEmb(df))
    d["extra"]["minus"] = d["extra"]["minus"].iloc[1:]
    with pytest.raises(AssertionError, match="training images"):
        runner.check_design(df, d, cfg)


def test_check_design_needs_leaked_and_clean_images():
    df = table()
    cfg = {"design": "planted", "dose": 0.1, "difficulty": "random"}
    d = runner.design_planted(df, cfg, 0, FakeEmb(df))
    d["leaked"] = np.zeros(len(d["test"]), bool)
    with pytest.raises(AssertionError, match="need both kinds"):
        runner.check_design(df, d, cfg)


def test_twin_cache_is_rebuilt_when_stale(tmp_path, monkeypatch):
    monkeypatch.setenv("LEAKAGE_DATA_ROOT", str(tmp_path))
    df = table(n_train=4, n_test=2)
    calls = []
    monkeypatch.setattr(runner.twins, "exact_hashes", lambda d: list(d.path))
    monkeypatch.setattr(runner.twins, "thumbnails", lambda d: None)
    monkeypatch.setattr(runner.twins, "mirror_thumbnails", lambda d: None)
    monkeypatch.setattr(runner.twins, "twin_groups",
                        lambda d, th, **k: calls.append(len(d)) or {d.path.iloc[0]: "g"})
    (tmp_path / "interim/twins").mkdir(parents=True)
    (tmp_path / "interim/twins/toy_0.98.json").write_text(json.dumps({"stale/0.png": "x"}))  # old format
    assert runner.twin_map(df, "toy", 0.98) == {df.path.iloc[0]: "g"} and calls == [6]
    assert runner.twin_map(df, "toy", 0.98) == {df.path.iloc[0]: "g"} and calls == [6]  # now cached
    runner.twin_map(df.iloc[1:], "toy", 0.98)  # other rows: rebuilt
    assert calls == [6, 5]
    runner.twin_map(df.iloc[1:], "toy", 0.98, mirror=True)  # mirrors: its own cache file
    assert calls == [6, 5, 5] and (tmp_path / "interim/twins/toy_0.98_mirror.json").exists()

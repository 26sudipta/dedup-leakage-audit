"""T17: run any experiment from a config file.

A config (JSON, in code/configs/) names the experiment, the dataset, the
learners, the design and the replicates. Three designs:

- "planted" (E1, E2a): leak-free base; f+ adds one transformed copy of each
  leaked test image, f- adds as many class-matched copies of random training
  images (code/src/leakage/plant.py).
- "planted_group" (E2b): the same, but on a leaf-disjoint split, and the
  planted image is another photo of the same leaf rather than a copy.
- "natural" (E1 natural duplicates, E3): a test image is leaked if its
  group (twin cluster) has training images; f- drops those training images,
  f+ drops an equal, class-matched random set of the others. The model
  trained on the full set is kept too, to reproduce the anchor's check.

One replicate = one seed; `seeds` are the draws for 1-NN and the linear
probe, `ft_seeds` the paired seeds for fine-tuning. For each replicate and learner the runner trains f+
and f- (and the full model, natural design), predicts every test image, and
writes runs/<run id>.json under the results folder: the config, seed, git
commit, per-image predictions and the estimands. Each trained model gets a row
in the results folder's run_log.csv the moment it starts, and its status is
updated when it ends. The results folder is results/, or $LEAKAGE_RESULTS_DIR
(Google Drive on Colab). A model whose predictions are already in the JSON is
not trained again, and fine-tuning resumes from its per-epoch checkpoint; both
are refused if they were made with a different config, test set or training set.
"""
import csv
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, embed, estimands, learners, plant, twins

PROJECT = data.PROJECT
RUN_LOG_FIELDS = ["run_id", "experiment", "dataset", "learner", "condition", "seed",
                  "git_commit", "status", "notes"]
LOADERS = {
    "cifar10": data.load_cifar10,
    "brain_mri_v2": lambda: data.load_brain_mri(2),
    "plantvillage_color": lambda: data.load_plantvillage("color"),
    "plantvillage_segmented": lambda: data.load_plantvillage("segmented"),
}


# Bookkeeping ------------------------------------------------------------------

def code_hash():
    """SHA-1 over the source of this package, so results and checkpoints name the exact code."""
    h = hashlib.sha1()
    for f in sorted(Path(__file__).parent.glob("*.py")):
        h.update(f.name.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()[:12]


def git_state():
    """(commit, dirty) where dirty means uncommitted changes under code/ only."""
    def git(*args):
        r = subprocess.run(["git", "-C", str(PROJECT), *args], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else ""
    return git("rev-parse", "--short", "HEAD") or "unknown", bool(git("status", "--porcelain", "--", "code"))


def results_dir():
    """$LEAKAGE_RESULTS_DIR (Google Drive on Colab, so records survive a reset), else results/."""
    return Path(os.environ.get("LEAKAGE_RESULTS_DIR", PROJECT / "results"))


def log_run(run_id, cfg, learner, condition, seed, status, notes="", commit=""):
    """Add or update a row in the run log (columns as created in T06)."""
    path = results_dir() / "run_log.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(",".join(RUN_LOG_FIELDS) + "\n")
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    row = {"run_id": run_id, "experiment": cfg["experiment"], "dataset": cfg["dataset"],
           "learner": learner, "condition": condition, "seed": seed, "git_commit": commit,
           "status": status, "notes": notes}
    for r in rows:
        if r["run_id"] == run_id:
            r.update({k: v for k, v in row.items() if v != "" or k == "status"})
            break
    else:
        rows.append(row)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


# Data preparation ---------------------------------------------------------------

def load_table(cfg, fraction=None, seed=0):
    """The loader table, with twin groups attached for datasets whose groups come from T12."""
    df = LOADERS[cfg["dataset"]]()
    if fraction:  # dry runs: a random share of each split
        df = (df.groupby("split", group_keys=False).sample(frac=fraction, random_state=seed)
              .sort_index())
    th = cfg.get("twin_threshold")
    if th:
        df = data.with_groups(df, twin_map(df, cfg["dataset"], th, cached=fraction is None,
                                           mirror=cfg.get("twin_mirror", False)))
    if cfg.get("cifair_groups"):  # T19: NCC misses most of ciFAIR's labelled duplicates
        df = data.merge_groups(df, "cifair_component")
    if cfg.get("patient_groups"):  # T21/T25: images of one figshare patient share a group
        df = data.merge_groups(df.assign(patient=data.brain_mri_patients(df)), "patient").drop(columns="patient")
    return df


def twin_map(df, name, threshold, cached=True, mirror=False):
    """T12 twin clusters over the whole table; cached in data/interim/twins/ for full tables.

    The cache records what it was made from (the table's paths, the threshold,
    the thumbnail size and filter, mirrors or not); a cache made from anything
    else, or in the old format without that record, is rebuilt rather than trusted.
    mirror: also join left-right mirrored copies (config "twin_mirror").
    """
    path = data.resolve_root() / f"interim/twins/{name}_{threshold}{'_mirror' if mirror else ''}.json"
    meta = {"paths_sha1": hashlib.sha1("\n".join(df.path).encode()).hexdigest(), "n": len(df),
            "threshold": threshold, "thumb": twins.THUMB, "resample": int(twins.RESAMPLE), "md5": True,
            "mirror": bool(mirror)}
    if cached and path.exists():
        saved = json.loads(path.read_text())
        if saved.get("meta") == meta:
            return saved["groups"]
        print(f"{path.name} was made from other data or settings; rebuilding it")
    thumbs = twins.thumbnails(df)
    groups = twins.twin_groups(df, threshold, thumbs=thumbs, hashes=twins.exact_hashes(df),
                               mirrors=twins.mirror_thumbnails(df) if mirror else None)
    if cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"meta": meta, "groups": groups}))
    return groups


class Embeddings:
    """Embeddings by row path, from the T13 cache, or computed here when allowed (dry runs).

    Copies and tinted images come from the config's T22 store
    (data/interim/embeddings/<dataset>__items_<config>.npz) when there is one.
    """

    def __init__(self, df, name, variant="plain", compute=False, config_name=None):
        self.compute, self.model, self.name = compute, None, name
        try:
            emb = embed.load_embeddings(df, name, variant, subset=compute)  # dry runs may use a share
        except (FileNotFoundError, ValueError):
            if not compute:
                raise
            emb = self._embed([data.read_image(p) for p in df.path])
        self.index = {p: i for i, p in enumerate(df.path)}
        self.emb = emb
        self.store_path = embed.item_store_path(name, config_name) if config_name else None
        self.store_index, self.store_emb, self.store_meta = {}, None, {}
        if self.store_path is not None and self.store_path.exists():
            self.store_index, self.store_emb, self.store_meta = embed.load_item_store(self.store_path)

    def _embed(self, images):
        if self.model is None:
            self.model = embed.load_model()
        return embed.embed_images(images, self.model)

    def rows(self, paths):
        return self.emb[[self.index[p] for p in paths]]

    def difficulty(self, train, test, seed):
        """plant.difficulty_scores for one replicate, cached in data/interim/difficulty/ (full tables only).

        The scores pick the easy and hard leaks, so they must be identical on
        every machine: a last-bit difference in the probe's arithmetic (another
        CPU, another BLAS kernel) could swap two images at the edge of the
        easiest or hardest fifth, and a T22 store would then miss the copies a
        run asks for. So the scores are computed once, saved with the rows
        and seed they belong to, and committed to git like the twin caches.
        """
        path, meta = difficulty_file(self.name, train, test, seed)
        if not self.compute and path.exists():
            return read_difficulty(path, meta, test)
        scores = plant.difficulty_scores(self.rows(train.path), train.label.to_numpy(),
                                         self.rows(test.path), test.label.to_numpy(), seed=seed)
        if not self.compute:  # dry runs (a share of the rows) are not cached
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"meta": meta, "scores": [float(x) for x in scores]}))
        return scores

    def items(self, items, colours=None):
        """Embeddings for Items: plain rows from the T13 cache, copies and tints from the T22 store."""
        out = np.zeros((len(items), embed.DIM), np.float32)
        todo = []
        for k, it in enumerate(items):
            key = embed.item_key(it)
            if key == it.path:
                out[k] = self.emb[self.index[it.path]]
            elif key in self.store_index:
                out[k] = self.store_emb[self.store_index[key]]
            else:
                todo.append(k)
        if todo:
            if not self.compute:
                raise RuntimeError(f"{len(todo)} copies or tinted images have no embedding in "
                                   f"{self.store_path}; run T22 (code/scripts/t22_embed_items.py) "
                                   "for this config first")
            ds = learners.ImageItems([items[k] for k in todo], tf=lambda im: im, colours=colours)
            out[todo] = self._embed(ds[k][0] for k in range(len(todo)))
        return out


def difficulty_file(name, train, test, seed):
    """(path, meta) of the committed difficulty scores for one replicate's rows (see Embeddings.difficulty)."""
    def rows_sha1(t):
        return hashlib.sha1("\n".join(f"{p}\t{y}" for p, y in zip(t.path, t.label)).encode()).hexdigest()
    meta = {"dataset": name, "train": rows_sha1(train), "test": rows_sha1(test), "seed": int(seed),
            "revision": embed.REVISION, "half": 0.5}
    path = (data.resolve_root() / "interim/difficulty" /
            f"{name}_s{seed}_{hashlib.sha1(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:10]}.json")
    return path, meta


def read_difficulty(path, meta, test):
    saved = json.loads(path.read_text())
    assert saved["meta"] == meta and len(saved["scores"]) == len(test), f"{path.name} does not fit these rows"
    return np.asarray(saved["scores"], np.float64)


class DifficultyCache:
    """Easy and hard leaks for fine-tuning alone: the committed difficulty scores, with no embeddings.

    Fine-tuning machines (Kaggle, Colab) have no DINOv2 cache, and the scores
    must be the committed ones anyway, so a missing file is an error here.
    """

    def __init__(self, name):
        self.name = name

    def difficulty(self, train, test, seed):
        path, meta = difficulty_file(self.name, train, test, seed)
        if not path.exists():
            raise FileNotFoundError(f"no committed difficulty scores for replicate {seed} ({path.name}); make "
                                    "them where the embeddings are (a cheap-learner run) and commit them")
        return read_difficulty(path, meta, test)


def replicate_config(cfg):
    """A config without its seed lists: everything one replicate's result depends on.

    Which seeds a config lists (or a run selects) changes no replicate, so resuming, checkpoint
    fingerprints and the summary scripts compare this (19 Oct 2026, when P5's cells got 18 seeds).
    """
    return {k: v for k, v in cfg.items() if k not in ("seeds", "ft_seeds")}


def items_for(rows, alpha=0.0):
    return [learners.Item(p, int(y), tint_alpha=alpha, tint_label=int(y))
            for p, y in zip(rows.path, rows.label)]


def model_items(d, m, alpha=0.0):
    """Model m's training Items for one replicate's design: kept rows plus any planted copies."""
    train = d["train"].drop(index=d["dropped"].get(m, []))
    out = items_for(train, alpha)
    if m in d["extra"]:
        out += copies_as_items(d["extra"][m], alpha)
    return out


def models_of(cfg):
    return ["plus", "minus"] + (["full"] if cfg["design"] == "natural" else [])


def design_digest(cfg, d, alpha=0.0):
    """SHA-1 naming one replicate's design exactly: every model's training images and the test set.

    T22 stores it per replicate; a run compares, so a store made for another
    design (other dose, other difficulty scores, other twin groups) is refused.
    """
    h = hashlib.sha1()
    for m in models_of(cfg):
        h.update(f"[{m}]".encode())
        h.update("\n".join(sorted(embed.item_key(it) for it in model_items(d, m, alpha))).encode())
    h.update(b"[test]")
    h.update("\n".join(embed.item_key(it) for it in items_for(d["test"], alpha)).encode())
    h.update(np.asarray(d["leaked"], np.uint8).tobytes())
    return h.hexdigest()


def copies_as_items(copies, alpha=0.0):
    # The tint follows the copy's training label, as it would for any training image.
    return [learners.Item(r.source, int(r.label), transform=r["transform"], seed=int(r.seed),
                          tint_alpha=alpha, tint_label=int(r.label)) for _, r in copies.iterrows()]


def design_planted(df, cfg, seed, emb):
    """Training sets for f+ and f-, the test rows and the leaked mask, for one replicate.

    A planted copy of test image i also leaks every test image in i's group
    (its test-set twins), so all of them count as leaked; w can exceed the dose.
    """
    rng = np.random.default_rng(seed)
    base = plant.leak_free_base(df)
    train, test = base[base.split == "train"], base[base.split == "test"]
    if cfg["difficulty"] == "random":  # random leaks ignore the scores, so the same images are drawn without them
        scores = np.zeros(len(test))
    elif hasattr(emb, "difficulty"):
        scores = emb.difficulty(train, test, seed)
    else:  # stand-in embeddings in the unit tests
        scores = plant.difficulty_scores(emb.rows(train.path), train.label.to_numpy(),
                                         emb.rows(test.path), test.label.to_numpy(), seed=seed)
    pos = plant.select_leaks(scores, cfg["dose"], cfg["difficulty"], rng)
    leaks, controls = plant.plan_copies(base, test.index[pos], rng, kappa=cfg.get("kappa", 1.0))
    leaked = test.group_id.isin(set(test.group_id.iloc[pos])).to_numpy()
    return {"train": train, "test": test, "leaked": leaked, "notes": {"sources": int(len(pos))},
            "extra": {"plus": leaks, "minus": controls}, "dropped": {}}


def design_planted_group(df, cfg, seed, emb=None):
    """E2b: leaks made of real same-group images (another photo of the same leaf).

    Groups (leaves) are split at random into train and test (test_fraction of
    the groups), so the base is group-disjoint. Then test leaves with two or
    more images are taken in random order: one image of each moves into f+'s
    training set and out of the test set, and the leaf's other test images
    are leaked. This stops once dose x N_test test images are leaked. f-
    instead gets class-matched transformed copies of random training images.
    (A random image split, as first planned, leaks 99% of PlantVillage's test
    images, which leaves no clean images to compare against; 18 Oct 2026.)
    """
    rng = np.random.default_rng(seed)
    groups = df.group_id.unique()
    test_groups = set(rng.choice(groups, size=int(round(cfg["test_fraction"] * len(groups))),
                                 replace=False))
    is_test = df.group_id.isin(test_groups)
    train, test = df[~is_test], df[is_test]
    target = int(round(cfg["dose"] * len(test)))
    sizes = test.group_id.value_counts()
    planted, leaked_groups, n_leaked = [], set(), 0
    for g in rng.permutation(np.sort(sizes.index[sizes >= 2].to_numpy())):
        if n_leaked >= target:
            break
        members = test.index[test.group_id == g].to_numpy()
        planted.append(rng.choice(members))
        leaked_groups.add(g)
        n_leaked += len(members) - 1
    planted = np.sort(planted)
    plus = plant.copy_rows(df.loc[planted], df.label.loc[planted].to_numpy(), "leak", rng, transform="")
    minus = plant.control_copies(train, df.label.loc[planted], rng)
    test = test.drop(index=planted)
    leaked = test.group_id.isin(leaked_groups).to_numpy()
    return {"train": train, "test": test, "leaked": leaked, "notes": {"sources": int(len(planted))},
            "extra": {"plus": plus, "minus": minus}, "dropped": {}}


def design_natural(df, cfg, seed, emb=None):
    """f- drops the leaking training images; f+ drops an equal, class-matched set of clean ones.

    Where a class has fewer clean than leaking training images (brain-MRI
    notumor), f+ also drops the shortfall from that class's leaking images, at
    random, so both models keep the same size and class mix; the shortfall is
    recorded in the run's notes.
    """
    rng = np.random.default_rng(seed)
    train, test = df[df.split == "train"], df[df.split == "test"]
    leaking = train.group_id.isin(set(test.group_id))
    drop_minus = train.index[leaking]
    drop_plus, shortfall = [], {}
    for cls, n in train[leaking].label.value_counts().sort_index().items():
        clean = train.index[(train.label == cls) & ~leaking].to_numpy()
        k = min(n, len(clean))
        drop_plus.extend(rng.choice(clean, size=k, replace=False))
        if k < n:
            dirty = train.index[(train.label == cls) & leaking].to_numpy()
            drop_plus.extend(rng.choice(dirty, size=n - k, replace=False))
            shortfall[str(cls)] = int(n - k)
    assert len(drop_plus) == len(drop_minus)
    leaked = test.group_id.isin(set(train.group_id[leaking])).to_numpy()
    return {"train": train, "test": test, "leaked": leaked, "extra": {},
            "notes": {"leaking_train": int(leaking.sum()), "plus_shortfall_by_label": shortfall},
            "dropped": {"plus": np.sort(drop_plus), "minus": drop_minus, "full": []}}


DESIGNS = {"planted": design_planted, "planted_group": design_planted_group, "natural": design_natural}


def training_rows(d, m):
    """(path of every training image, its group's source path) for model m, as a DataFrame.

    Planted copies are listed under their source path, so a copy of a test
    image counts as that test image's group.
    """
    train = d["train"].drop(index=d["dropped"].get(m, []))
    rows = pd.DataFrame({"source": train.path.to_numpy(), "label": train.label.to_numpy()})
    if m in d["extra"]:
        extra = d["extra"][m][["source", "label"]]
        rows = pd.concat([rows, extra], ignore_index=True)
    return rows


def check_design(df, d, cfg):
    """Fail fast, before any training, if a replicate's design is not what the plan says.

    Checks (added 18 Oct 2026, after the Phase 1-3 review):
    - train and test share no image, and no path appears twice in the test set;
    - the leaked mask has one entry per test image, with at least one leaked
      and one clean image, and twins in the test set are all leaked or all clean;
    - no clean test image has its group anywhere in any model's training set
      (no accidental leak), and f- sees no leaked test image's group;
    - every leaked test image's group is in f+'s training set (planted designs);
    - f+ and f- have the same size, and the same class mix when labels are kept (kappa 1).
    """
    test, leaked = d["test"], np.asarray(d["leaked"], bool)
    group_of = df.set_index("path").group_id
    assert test.path.is_unique, "a test image appears twice"
    assert not set(d["train"].path) & set(test.path), "an image is in both the training and the test set"
    assert len(leaked) == len(test), f"leaked mask has {len(leaked)} entries for {len(test)} test images"
    assert 0 < leaked.sum() < len(test), f"{leaked.sum()} of {len(test)} test images leaked; need both kinds"
    per_group = pd.Series(leaked).groupby(test.group_id.to_numpy()).nunique()
    assert (per_group == 1).all(), "a test group is part leaked, part clean"
    leaked_groups = set(test.group_id[leaked])
    clean_groups = set(test.group_id[~leaked])
    models = ["plus", "minus"] + (["full"] if cfg["design"] == "natural" else [])
    sets = {}
    for m in models:
        rows = training_rows(d, m)
        groups = set(group_of.loc[rows.source])
        assert not groups & clean_groups, f"{m}: a clean test image's group is in its training set"
        sets[m] = rows, groups
    assert not sets["minus"][1] & leaked_groups, "f- sees a leaked test image's group"
    if cfg["design"] in ("planted", "planted_group"):
        assert leaked_groups <= sets["plus"][1], "some leaked test group has no image in f+'s training set"
    plus, minus = sets["plus"][0], sets["minus"][0]
    assert len(plus) == len(minus), f"f+ has {len(plus)} training images, f- {len(minus)}"
    if cfg.get("kappa", 1.0) == 1.0:
        assert (plus.label.value_counts().sort_index().equals(minus.label.value_counts().sort_index())), \
            "f+ and f- have different class mixes"


# Running ------------------------------------------------------------------------

def tint_level(cfg, df, colours, full=True):
    """(alpha, border-only probe balanced accuracy) for a config's border tint.

    No "tint_target" key: no tint and no probe. A config with "tint_alpha"
    (fixed at T22 so that every machine tints identically) uses it, and on a
    full run the probe must still land within 0.02 of the target; otherwise
    alpha is calibrated here (plant.calibrate_tint). E2a's no-tint level
    (target null) reports the untinted border's accuracy.
    """
    if "tint_target" not in cfg:
        return 0.0, None
    tr, te = df[df.split == "train"], df[df.split == "test"]
    probe = plant.BorderProbe([data.read_image(p) for p in tr.path], tr.label.to_numpy(),
                              [data.read_image(p) for p in te.path], te.label.to_numpy(), colours)
    target = cfg["tint_target"]
    if target is None:
        return 0.0, float(probe.accuracy(0.0))
    if "tint_alpha" in cfg:
        alpha = float(cfg["tint_alpha"])
        acc = float(probe.accuracy(alpha))
        if full and abs(acc - target) > 0.02:
            raise ValueError(f"tint_alpha {alpha} gives border-only accuracy {acc:.3f}, not {target} +/- 0.02")
        return alpha, acc
    alpha, acc = plant.calibrate_tint(probe, target)
    return float(alpha), float(acc)


def prepare(cfg, fraction=None, compute_embeddings=False, only_learners=None):
    """What every replicate of a config shares: (table, classes, embeddings, alpha, probe accuracy, colours).

    Embeddings are loaded only for the cheap learners (and dry runs of easy or hard leaks); fine-tuning
    alone reads the committed difficulty scores for easy and hard leaks and needs nothing else.
    """
    df = load_table(cfg, fraction)
    n_classes = df.label.nunique()
    emb = None
    cheap = bool(set(only_learners or cfg["learners"]) & {"1nn", "linear"})
    scored = cfg["design"] == "planted" and cfg["difficulty"] != "random"
    if cheap or (scored and fraction):
        emb = Embeddings(df, cfg["dataset"], compute=compute_embeddings, config_name=cfg["name"])
    elif scored:
        emb = DifficultyCache(cfg["dataset"])
    colours = plant.class_colours(n_classes)
    alpha, tint_acc = tint_level(cfg, df, colours, full=fraction is None)
    return df, n_classes, emb, alpha, tint_acc, colours


def variant_items(cfg, seeds=None):
    """T22: every copy or tinted image the cheap learners need over a config's replicates.

    Returns (unique Items keyed by item_key, {seed: design digest}, alpha,
    border-only probe accuracy, class colours). Plain images are left out;
    they are in the T13 cache already.
    """
    df, _, emb, alpha, tint_acc, colours = prepare(cfg)
    items, digests = {}, {}
    for seed in seeds if seeds is not None else cfg["seeds"]:
        d = DESIGNS[cfg["design"]](df, cfg, seed, emb)
        check_design(df, d, cfg)
        for it in items_for(d["test"], alpha) + [i for m in models_of(cfg) for i in model_items(d, m, alpha)]:
            key = embed.item_key(it)
            if key != it.path:
                items.setdefault(key, it)
        digests[str(seed)] = design_digest(cfg, d, alpha)
    return items, digests, alpha, tint_acc, colours


def fit_predict(learner, cfg, train_items, test_items, n_classes, seed, emb, colours, checkpoint,
                epochs=None, device=None, fingerprint=None, log=None):
    if learner in ("1nn", "linear"):
        xtr, xte = emb.items(train_items, colours), emb.items(test_items, colours)
        ytr = np.array([it.label for it in train_items])
        if learner == "1nn":
            return learners.one_nn(xtr, ytr, xte)
        return learners.linear_probe(xtr, ytr, xte, seed=seed)[0]
    r = learners.recipe(learner, cfg["dataset"])
    if epochs:
        import dataclasses
        r = dataclasses.replace(r, epochs=epochs)
    res = learners.fit(train_items, n_classes, r, seed, checkpoint=checkpoint, colours=colours,
                       device=device, fingerprint=fingerprint, log=log)
    return learners.predict(res.model, test_items, r, device=device, colours=colours)[0]


def run(cfg, fraction=None, epochs=None, compute_embeddings=False, only_learners=None, device=None,
        only_seeds=None, expected_designs=None, on_record=None):
    """Run every replicate and learner in a config; returns the list of JSON paths written.

    only_seeds: run just these replicates (the record keeps the whole config).
    expected_designs: {seed: design digest} that a full run's replicates must match (Phase 6 checks
    every machine builds the very designs computed in the cloud from the committed caches).
    on_record: called with each finished record's path (Phase 6 pushes it to GitHub at once).
    """
    commit, dirty = git_state()
    if not fraction and (dirty or commit == "unknown") and os.environ.get("LEAKAGE_ALLOW_DIRTY") != "1":
        # A real run must be traceable to a commit; dry runs may use work in progress.
        raise RuntimeError(f"code is {'not in git' if commit == 'unknown' else 'uncommitted'}; commit it "
                           "before a real run (or set LEAKAGE_ALLOW_DIRTY=1 for a throwaway test)")
    chash = code_hash()
    df, n_classes, emb, alpha, tint_acc, colours = prepare(cfg, fraction, compute_embeddings, only_learners)

    tag = "_dry" if fraction else ""
    written = []
    chosen = only_learners or cfg["learners"]
    seeds_for = {l: [s for s in (cfg["ft_seeds"] if l.startswith("ft_") and "ft_seeds" in cfg else cfg["seeds"])
                     if only_seeds is None or s in only_seeds] for l in chosen}
    for seed in sorted(set().union(*seeds_for.values())):
        d = DESIGNS[cfg["design"]](df, cfg, seed, emb)
        check_design(df, d, cfg)
        digest = design_digest(cfg, d, alpha)
        if expected_designs is not None and not fraction and expected_designs.get(str(seed)) != digest:
            raise ValueError(f"replicate {seed} of {cfg['name']} is not the expected design "
                             f"({expected_designs.get(str(seed))}, built {digest}); stop and check the data")
        store_meta = getattr(emb, "store_meta", None)
        cheap_now = any(l in ("1nn", "linear") and seed in seeds_for[l] for l in chosen)
        if store_meta and cheap_now and not fraction:  # fine-tuning never reads the store
            want = store_meta.get("designs", {}).get(str(seed))
            if want is not None and want != digest:
                raise ValueError(f"replicate {seed} differs from the design {emb.store_path.name} was "
                                 "embedded for; re-run T22 for this config")
        test_items = items_for(d["test"], alpha)
        test_rec = {"path": d["test"].path.tolist(), "label": d["test"].label.tolist(),
                    "group_id": d["test"].group_id.tolist(), "leaked": d["leaked"].astype(int).tolist()}
        models = models_of(cfg)
        for learner in [l for l in chosen if seed in seeds_for[l]]:
            run_id = f"{cfg['name']}{tag}_{learner}_s{seed}"
            out = results_dir() / "runs" / f"{run_id}.json"
            rec = {"run_id": run_id, "config": cfg, "seed": seed, "learner": learner,
                   "git_commit": commit, "code_dirty": dirty, "code_hash": chash, "dry_run_fraction": fraction,
                   "epochs_override": epochs, "tint_alpha": alpha, "tint_probe_accuracy": tint_acc,
                   "design_notes": d.get("notes", {}), "design_digest": digest, "test": test_rec,
                   "item_store": ({"file": emb.store_path.name, "code_hash": store_meta.get("code_hash"),
                                   "git_commit": store_meta.get("git_commit")} if store_meta else None),
                   "pred": {}, "seconds": {}, "fingerprint": {}}
            if out.exists():  # resume, but only the very same run
                old = json.loads(out.read_text())
                if ((replicate_config(old["config"]), old["test"], old.get("epochs_override"))
                        != (replicate_config(cfg), test_rec, epochs)):
                    raise ValueError(f"{out} was made with another config or test set; "
                                     "move it away before rerunning")
                if old.get("design_digest", digest) != digest:
                    raise ValueError(f"{out} was made from another design; move it away before rerunning")
                if old.get("code_hash") != chash:
                    raise ValueError(f"{out} was made with other code (hash {old.get('code_hash')}, now "
                                     f"{chash}); move it away before rerunning")
                rec = old | {"design_digest": digest}
            for m in models:
                if m in rec["pred"]:
                    if learner.startswith("ft_"):
                        print(f"{run_id}_{m}: already done, skipped", flush=True)
                    continue
                train_items = model_items(d, m, alpha)
                model_id = f"{run_id}_{m}"
                fingerprint = hashlib.sha1(json.dumps(
                    [replicate_config(cfg), seed, learner, m, fraction, epochs, chash,
                     [(i.path, i.label, i.transform, int(i.seed), i.tint_alpha) for i in train_items]],
                    sort_keys=True).encode()).hexdigest()
                log_run(model_id, cfg, learner, f"{cfg['condition']}/{m}", seed, "started",
                        notes=f"dry run {fraction}" if fraction else "", commit=commit + ("+dirty" if dirty else ""))
                t0 = time.time()
                ck = learners_checkpoint(model_id) if learner.startswith("ft_") else None
                try:
                    pred = fit_predict(learner, cfg, train_items, test_items, n_classes, seed, emb,
                                       colours, ck, epochs, device, fingerprint, log=model_id)
                except Exception as e:
                    log_run(model_id, cfg, learner, "", seed, "failed", notes=repr(e)[:200])
                    raise
                pred = np.asarray(pred)
                assert pred.shape == (len(test_items),), f"{model_id}: {pred.shape} predictions for {len(test_items)} images"
                assert ((pred >= 0) & (pred < n_classes)).all(), f"{model_id}: predicted label out of range"
                rec["pred"][m] = pred.astype(int).tolist()
                rec["seconds"][m] = round(time.time() - t0, 1)
                rec["n_train"] = rec.get("n_train", {}) | {m: len(train_items)}
                rec["fingerprint"][m] = fingerprint
                if learner.startswith("ft_"):  # Phase 6 trains every model on the same GPU type (a T4)
                    rec["device"] = rec.get("device", {}) | {m: learners.device_name(device)}
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(rec))
                log_run(model_id, cfg, learner, "", seed, "done")
            y = np.asarray(rec["test"]["label"])
            plus = np.asarray(rec["pred"]["plus"]) == y
            minus = np.asarray(rec["pred"]["minus"]) == y
            est = estimands.point_estimates(plus, minus, np.asarray(rec["test"]["leaked"]))
            est["identity_gap"] = float(estimands.identity_gap(
                estimands.per_replicate(plus, minus, rec["test"]["leaked"]))[0, 0])
            if "full" in rec["pred"]:
                full = np.asarray(rec["pred"]["full"]) == y
                clean = ~np.asarray(rec["test"]["leaked"], bool)
                est["delta_test_full"] = float(full.mean() - full[clean].mean())
            assert abs(est["identity_gap"]) < 1e-9, f"{run_id}: identity gap {est['identity_gap']}"
            rec["estimands"] = est
            out.write_text(json.dumps(rec))
            written.append(out)
            if on_record:
                on_record(out)
    return written


def learners_checkpoint(model_id):
    """Where a fine-tuning run checkpoints: $LEAKAGE_CHECKPOINT_DIR (Google Drive on Colab)."""
    d = Path(os.environ.get("LEAKAGE_CHECKPOINT_DIR", PROJECT / "results/checkpoints"))
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{model_id}.pt"

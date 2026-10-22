"""T14: plant leaks with known size and location, and plant a border-tint shortcut.

How a planted leak is made (6-page plan, section 5):
1. Leak-free base: drop every training image whose group (twin cluster,
   patient or leaf) also has a test image.
2. Score how hard each test image is with a linear probe trained on one half
   of the training set, so the choice never uses the models being measured.
3. Pick dose x N_test test images: at random, from the easiest fifth, or from
   the hardest fifth.
4. f+ trains on the base plus one transformed copy of each picked test image,
   with its true label. f- trains on the base plus the same number of
   transformed copies of random training images, matched class by class, so
   both models see the same amount of data with the same class mix.

Copies are described, not stored: each planted row names its source image,
the transform and a seed, and make_copy() rebuilds the same pixels every time.
Each copy gets one of the five transforms, chosen uniformly at random
(decided 18 Oct 2026).

The border-tint shortcut (E2a): every image, train and test, gets its border
(everything outside the central 60% of each side) blended towards a colour
that codes its class. The blend weight alpha is calibrated so a border-only
probe reaches a target balanced accuracy on the test images. The probe is a
logistic regression on the mean colour of the four border strips (top,
bottom, left, right; 12 numbers). It measures how much the border's colour
gives away, with the same yardstick on every dataset (decided 18 Oct 2026).
An untinted CIFAR-10 border already gives this probe well above chance, so
"chance" in E2a means no tint, and its achieved accuracy is reported.
"""
import colorsys

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from . import transforms

FIFTH = 0.2
CENTRE = 0.6


# Leak-free base and difficulty ----------------------------------------------

def leak_free_base(df):
    """Drop training rows that share a group_id with any test row."""
    test_groups = set(df.group_id[df.split == "test"])
    keep = (df.split == "test") | ~df.group_id.isin(test_groups)
    return df[keep]


def linear_probe(seed=0):
    """Logistic regression with balanced class weights (the plan's linear probe)."""
    return LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)


def fit_probe(x, y, seed=0):
    """Fit the linear probe and fail fast if it stopped before converging.

    A probe cut off at max_iter still predicts, but its numbers then depend on
    the iteration limit; on the full CIFAR-10 and brain-MRI embeddings it
    converges in about 60 and 110 of the 1,000 iterations (checked 18 Oct 2026).
    """
    probe = linear_probe(seed).fit(x, y)
    if (np.asarray(probe.n_iter_) >= probe.max_iter).any():
        raise RuntimeError(f"linear probe did not converge in {probe.max_iter} iterations")
    return probe


def difficulty_scores(train_emb, train_labels, test_emb, test_labels, seed=0):
    """Probability of the true class for each test image, from a probe on half the training set.

    Higher means easier. The half is a class-stratified random half chosen by seed.
    """
    half, _ = train_test_split(np.arange(len(train_labels)), train_size=0.5,
                               stratify=train_labels, random_state=seed)
    scaler = StandardScaler().fit(train_emb[half])
    probe = fit_probe(scaler.transform(train_emb[half]), np.asarray(train_labels)[half], seed)
    proba = probe.predict_proba(scaler.transform(test_emb))
    col = {c: i for i, c in enumerate(probe.classes_)}
    return proba[np.arange(len(test_labels)), [col[y] for y in test_labels]]


def select_leaks(scores, dose, mode, rng):
    """Positions (into scores) of the test images to leak, sorted.

    mode "random" samples from all test images; "easy" from the fifth with the
    highest scores; "hard" from the fifth with the lowest. Ties are broken by
    position, so the fifth is always the same set.
    """
    n_test = len(scores)
    n = int(round(dose * n_test))
    order = np.lexsort((np.arange(n_test), -np.asarray(scores)))  # easiest first
    k = int(round(FIFTH * n_test))
    pool = {"random": np.arange(n_test), "easy": order[:k], "hard": order[-k:]}[mode]
    if n > len(pool):
        raise ValueError(f"dose {dose} needs {n} images but the {mode} pool has {len(pool)}")
    return np.sort(rng.choice(pool, size=n, replace=False))


# Planted copies ---------------------------------------------------------------

def plan_copies(base, leak_rows, rng, kappa=1.0):
    """The extra training rows for f+ (leaks) and f- (size-matched controls).

    base: leak-free loader table; leak_rows: index labels of its test rows to leak.
    Returns two DataFrames with columns source (path), label, transform, seed,
    kind ("leak" or "control"), source_split. With kappa < 1, each leak keeps
    its true label with probability kappa and gets another class otherwise.
    """
    leaks = base.loc[leak_rows]
    n_classes = base.label.nunique()
    labels = leaks.label.to_numpy().copy()
    flip = rng.random(len(labels)) >= kappa
    labels[flip] = (labels[flip] + rng.integers(1, n_classes, flip.sum())) % n_classes

    plus = copy_rows(leaks, labels, "leak", rng)
    return plus, control_copies(base[base.split == "train"], leaks.label, rng)


def copy_rows(src, labels, kind, rng, transform=None):
    """Planted-copy rows for source rows; a random transform each unless one is given ("" = none)."""
    names = list(transforms.TRANSFORMS)
    return pd.DataFrame({"source": src.path.to_numpy(), "label": np.asarray(labels),
                         "transform": rng.choice(names, size=len(src)) if transform is None
                         else [transform] * len(src),
                         "seed": rng.integers(0, 2**31 - 1, size=len(src)),
                         "kind": kind, "source_split": src.split.to_numpy()})


def control_copies(train, labels, rng):
    """Transformed copies of random training images, matching `labels` class by class."""
    picks = []
    for cls, n in pd.Series(np.asarray(labels)).value_counts().sort_index().items():
        pool = train.index[train.label == cls].to_numpy()
        picks.extend(rng.choice(pool, size=n, replace=False))
    controls = train.loc[np.sort(picks)]
    return copy_rows(controls, controls.label.to_numpy(), "control", rng)


def make_copy(image, transform, seed):
    """Rebuild a planted copy's pixels from its row."""
    return transforms.TRANSFORMS[transform](image, np.random.default_rng(int(seed)))


# Border tint -----------------------------------------------------------------

def class_colours(n_classes):
    """One fully saturated colour per class, evenly spaced in hue, as uint8 RGB."""
    return np.array([[round(255 * c) for c in colorsys.hsv_to_rgb(k / n_classes, 1, 1)]
                     for k in range(n_classes)], np.uint8)


def border_mask(height, width, centre=CENTRE):
    """True outside the central `centre` share of each side."""
    m = np.ones((height, width), bool)
    h0, w0 = round(height * (1 - centre) / 2), round(width * (1 - centre) / 2)
    m[h0:height - h0, w0:width - w0] = False
    return m


def tint(image, label, alpha, colours):
    """Blend the border towards the class colour: (1 - alpha) * pixel + alpha * colour."""
    a = np.asarray(image.convert("RGB"), np.float32)
    m = border_mask(*a.shape[:2])
    a[m] = (1 - alpha) * a[m] + alpha * colours[label].astype(np.float32)
    return Image.fromarray(np.round(a).astype(np.uint8))


def strip_masks(height, width, centre=CENTRE):
    """The border split into four strips: top and bottom (full width), left and right."""
    h0, w0 = round(height * (1 - centre) / 2), round(width * (1 - centre) / 2)
    masks = np.zeros((4, height, width), bool)
    masks[0, :h0], masks[1, height - h0:] = True, True
    masks[2, h0:height - h0, :w0], masks[3, h0:height - h0, width - w0:] = True, True
    return masks


def border_view(image):
    """What the border-only probe sees: the mean R, G, B of each of the four border strips (12 numbers)."""
    a = np.asarray(image.convert("RGB"), np.float32) / 255.0
    return np.concatenate([a[m].mean(axis=0) for m in strip_masks(*a.shape[:2])])


class BorderProbe:
    """Border-only probe accuracy as a function of alpha, without re-tinting every image.

    Tinting is linear in alpha and strip means are too, so the view of a
    tinted image is (1 - alpha) * view(image) + alpha * (class colour, four
    times). The views are computed once; each alpha then costs one probe fit.
    (The probe sees unrounded values; tint() rounds pixels to whole grey levels.)
    """

    def __init__(self, train_images, train_labels, test_images, test_labels, colours=None, seed=0):
        self.ytr, self.yte = np.asarray(train_labels), np.asarray(test_labels)
        n_classes = len(set(self.ytr))
        self.colours = class_colours(n_classes) if colours is None else colours
        self.vtr = np.stack([border_view(im) for im in train_images])
        self.vte = np.stack([border_view(im) for im in test_images])
        colour_views = np.tile(self.colours.astype(np.float32) / 255.0, (1, 4))
        self.ctr, self.cte = colour_views[self.ytr], colour_views[self.yte]
        self.seed = seed

    def accuracy(self, alpha):
        xtr = (1 - alpha) * self.vtr + alpha * self.ctr
        xte = (1 - alpha) * self.vte + alpha * self.cte
        scaler = StandardScaler().fit(xtr)
        probe = fit_probe(scaler.transform(xtr), self.ytr, self.seed)
        return balanced_accuracy_score(self.yte, probe.predict(scaler.transform(xte)))


def calibrate_tint(probe, target, tol=0.02, steps=20):
    """The alpha whose border-only probe accuracy is closest to target, by bisection.

    probe: a BorderProbe. target None means no shortcut (alpha 0). If the
    untinted border already reaches the target, alpha is 0 and the achieved
    accuracy shows by how much it overshoots. Stops once within 0.005;
    raises if nothing lands within tol. Returns (alpha, achieved balanced accuracy).
    """
    a0 = probe.accuracy(0.0)
    if target is None or a0 >= target - tol:
        return 0.0, a0
    lo, hi, best = 0.0, 1.0, (0.0, a0)
    for _ in range(steps):
        mid = (lo + hi) / 2
        a = probe.accuracy(mid)
        if abs(a - target) < abs(best[1] - target):
            best = (mid, a)
        if abs(a - target) <= 0.005:
            break
        lo, hi = (mid, hi) if a < target else (lo, mid)
    if abs(best[1] - target) > tol:
        raise ValueError(f"no alpha reached balanced accuracy {target} +/- {tol}; best {best}")
    return best

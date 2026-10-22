"""T12: find near-identical images ("twins") the way the anchor paper does.

Each image becomes a 64 x 64 grayscale thumbnail, flattened, mean-centred and
scaled to unit length. The dot product of two such vectors is their normalised
cross-correlation (NCC): 1 for the same picture up to brightness and contrast,
about 0 for unrelated pictures. All pairs are compared with block matrix
products, so memory stays bounded however large the dataset is.

Twins are pairs with NCC at or above a threshold (the plan uses 0.95, 0.98 and
0.995); exact copies are found separately by MD5. Clusters are the connected
components of the twin pairs, so A~B and B~C put A, B and C in one group.

Resizing filter: PIL's bilinear filter (Image.BILINEAR, which PIL antialiases
when shrinking). Recorded 18 Oct 2026. The anchor does not name one, but at T18
PIL's Lanczos filter reproduces all three of its brain-MRI numbers exactly (460
test images at 0.98, 432 at 0.995, median best match 0.919), so the anchor most
likely used Lanczos. Bilinear stays: it flags those 460 plus 19 more (Lanczos
NCC 0.970-0.98), and it finds more of ciFAIR's duplicates (T19) and of the
planted CIFAR-10 resize copies (T20).

Known misses, by design: a horizontally flipped copy or a copy cropped by
5-15% no longer lines up pixel for pixel, so its NCC drops well below 0.95.
Flips are caught when twin_groups() is given mirror thumbnails (configs set
"twin_mirror": true); on brain-MRI v2 the other six orientations of T21's
8-orientation check add only 6 test images at 0.98, so left-right is enough.
"""
import hashlib

import numpy as np
import pandas as pd
from PIL import Image

from . import data

THUMB = 64
THRESHOLDS = (0.95, 0.98, 0.995)
RESAMPLE = Image.BILINEAR


def thumbnail(image, resample=RESAMPLE):
    """A PIL image or array as a unit-length, mean-centred float32 vector of 64*64.

    resample is the PIL resizing filter; T18 tries the others to see how much
    the anchor's unstated choice moves the twin count.
    """
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    v = np.asarray(image.convert("L").resize((THUMB, THUMB), resample), np.float32).ravel()
    v = v - v.mean()
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v  # a flat image stays all zeros and matches nothing


def thumbnails(df, root=None, resample=RESAMPLE):
    """Thumbnails for every row of a loader table, as an N x 4096 float32 array."""
    return np.stack([thumbnail(data.read_image(p, root), resample) for p in df.path])


def exact_hashes(df, root=None):
    """MD5 of each file's bytes; for CIFAR-10, of the image's raw pixel bytes."""
    root = data.resolve_root(root)
    out = []
    for p in df.path:
        if "#" in p:
            raw = np.asarray(data.read_image(p, root)).tobytes()
        else:
            raw = (root / p).read_bytes()
        out.append(hashlib.md5(raw).hexdigest())
    return out


def find_pairs(a, b=None, threshold=0.95, block=1024):
    """All pairs with NCC >= threshold, as a DataFrame (i, j, ncc).

    With b given, i indexes a and j indexes b. Without it, pairs are within a
    and only i < j is returned. Blocks of `block` rows keep memory bounded.
    """
    within = b is None
    b = a if within else b
    found = []
    for s in range(0, len(a), block):
        sim = a[s:s + block] @ b.T
        if within:  # keep j > i only
            rows = np.arange(s, s + len(sim))[:, None]
            sim[np.arange(len(b))[None, :] <= rows] = -np.inf
        i, j = np.nonzero(sim >= threshold)
        found.append(pd.DataFrame({"i": i + s, "j": j, "ncc": sim[i, j]}))
    return pd.concat(found, ignore_index=True) if found else pd.DataFrame(columns=["i", "j", "ncc"])


def best_match(a, b, block=1024):
    """For each row of a, its most similar row of b: (index into b, NCC)."""
    idx, score = [], []
    for s in range(0, len(a), block):
        sim = a[s:s + block] @ b.T
        k = sim.argmax(axis=1)
        idx.append(k)
        score.append(sim[np.arange(len(k)), k])
    return np.concatenate(idx), np.concatenate(score)


def clusters(n, pairs):
    """Connected components of the pairs: one component id (0..n-1) per item."""
    return np.asarray(data._components(zip(pairs.i, pairs.j), n))


def mirror_thumbnails(df, root=None, resample=RESAMPLE):
    """Thumbnails of every row's left-right mirror image, as an N x 4096 float32 array."""
    return np.stack([thumbnail(data.read_image(p, root).transpose(Image.FLIP_LEFT_RIGHT), resample)
                     for p in df.path])


def mirror_pairs(thumbs, mirrors, threshold=0.95, block=1024):
    """Pairs (i < j) where image i's mirror image has NCC >= threshold with image j.

    NCC(mirror(a), b) equals NCC(a, mirror(b)), so one direction finds them
    all. An image paired with its own mirror (a left-right symmetric picture)
    is not a pair.
    """
    p = find_pairs(mirrors, thumbs, threshold=threshold, block=block)
    p = p[p.i != p.j]
    i, j = np.minimum(p.i, p.j), np.maximum(p.i, p.j)
    return pd.DataFrame({"i": i, "j": j}).drop_duplicates().reset_index(drop=True)


def twin_groups(df, threshold=0.98, thumbs=None, hashes=None, root=None, mirrors=None):
    """Group ids from twin clusters over the whole table, train and test together.

    An image joins a cluster if its NCC with any member is >= threshold or its
    MD5 equals a member's. With mirrors (from mirror_thumbnails), an image
    also joins if its left-right mirror image has NCC >= threshold with a
    member: brain-MRI v2 holds hundreds of pixel-exact mirrored copies across
    its official split, which plain NCC cannot see (found 18 Oct 2026).
    Returns {path: group id} for every image in a cluster of two or more,
    ready for data.with_groups(); singletons are left out.
    """
    if thumbs is None:
        thumbs = thumbnails(df, root)
    pairs = find_pairs(thumbs, threshold=threshold)[["i", "j"]]
    if mirrors is not None:
        assert mirrors.shape == thumbs.shape, "one mirror thumbnail per image"
        pairs = pd.concat([pairs, mirror_pairs(thumbs, mirrors, threshold)], ignore_index=True)
    if hashes is not None:
        first = pd.Series(range(len(df))).groupby(list(hashes)).transform("min")
        same = first.values != np.arange(len(df))
        pairs = pd.concat([pairs, pd.DataFrame({"i": first.values[same], "j": np.nonzero(same)[0]})])
    comp = clusters(len(df), pairs)
    size = np.bincount(comp, minlength=len(df))[comp]
    name = f"{df.dataset.iloc[0]}:twin{threshold}{'m' if mirrors is not None else ''}:"
    return {p: name + str(c) for p, c, k in zip(df.path, comp, size) if k > 1}

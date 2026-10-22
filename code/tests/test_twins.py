"""T12: the twin search finds JPEG, resize and noise copies, and misses flips and crops.

Uses synthetic smooth images, so it needs no downloaded data.
"""
import numpy as np
import pandas as pd
from PIL import Image

from leakage import transforms, twins


def smooth_images(n, size=128, seed=0):
    """Random but smooth RGB pictures: low-resolution noise blown up bilinearly."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (n, 8, 8, 3), dtype=np.uint8)
    return [Image.fromarray(s).resize((size, size), Image.BILINEAR) for s in small]


def test_thumbnail_is_unit_and_centred():
    v = twins.thumbnail(smooth_images(1)[0])
    assert v.shape == (64 * 64,) and v.dtype == np.float32
    assert abs(v.mean()) < 1e-6 and abs(np.linalg.norm(v) - 1) < 1e-5
    flat = twins.thumbnail(Image.new("L", (32, 32), 7))
    assert not flat.any()  # a flat image has no direction and matches nothing


def test_ncc_ignores_brightness_and_contrast():
    a = np.asarray(smooth_images(1)[0].convert("L"), np.float32)
    b = Image.fromarray(np.clip(0.5 * a + 60, 0, 255).astype(np.uint8))
    assert twins.thumbnail(Image.fromarray(a.astype(np.uint8))) @ twins.thumbnail(b) > 0.999


def copy_scores(name, n=60):
    images = smooth_images(n)
    rng = np.random.default_rng(1)
    orig = np.stack([twins.thumbnail(im) for im in images])
    copies = np.stack([twins.thumbnail(transforms.TRANSFORMS[name](im, rng)) for im in images])
    return np.diag(copies @ orig.T)


def test_finds_jpeg_resize_noise_copies():
    for name in ["jpeg", "resize", "noise"]:
        assert (copy_scores(name) >= 0.95).all(), name


def test_flips_and_crops_are_known_misses():
    for name in ["flip", "crop"]:
        assert (copy_scores(name) < 0.95).mean() > 0.9, name


def test_find_pairs_and_clusters():
    images = smooth_images(5)
    rng = np.random.default_rng(2)
    # 0..4 originals, 5 = JPEG of 0, 6 = noise of 5 (so 0, 5, 6 chain), 7 = resize of 3
    extra = [transforms.jpeg(images[0], rng)]
    extra.append(transforms.noise(extra[0], rng))
    extra.append(transforms.resize(images[3], rng))
    t = np.stack([twins.thumbnail(im) for im in images + extra])
    pairs = twins.find_pairs(t, threshold=0.95, block=3)  # small block exercises the blocking
    assert set(zip(pairs.i, pairs.j)) == {(0, 5), (0, 6), (5, 6), (3, 7)}
    assert (pairs.i < pairs.j).all()
    comp = twins.clusters(len(t), pairs)
    assert comp[0] == comp[5] == comp[6] and comp[3] == comp[7] and len(set(comp)) == 5
    across = twins.find_pairs(t[5:], t[:5], threshold=0.95)
    assert set(zip(across.i, across.j)) == {(0, 0), (1, 0), (2, 3)}
    k, s = twins.best_match(t[5:], t[:5])
    assert k.tolist() == [0, 0, 3] and (s >= 0.95).all()


def test_twin_groups_joins_ncc_and_md5():
    images = smooth_images(4)
    rng = np.random.default_rng(3)
    t = np.stack([twins.thumbnail(im) for im in images + [transforms.jpeg(images[1], rng)]])
    df = pd.DataFrame({"dataset": "toy", "path": list("abcde")})
    groups = twins.twin_groups(df, 0.98, thumbs=t, hashes=["h0", "h1", "h2", "h0", "h4"])
    assert groups["a"] == groups["d"]  # same MD5
    assert groups["b"] == groups["e"]  # JPEG copy
    assert groups["a"] != groups["b"] and "c" not in groups


def test_twin_groups_with_mirrors_joins_flipped_copies():
    # Found 18 Oct 2026: brain-MRI v2 holds pixel-exact left-right mirror copies across its split.
    images = smooth_images(4)
    sym = Image.fromarray(np.concatenate([np.asarray(images[3])[:, :64],
                                          np.asarray(images[3])[:, :64][:, ::-1]], axis=1))
    images = images[:3] + [sym, images[1].transpose(Image.FLIP_LEFT_RIGHT)]  # e = mirror of b; d symmetric
    t = np.stack([twins.thumbnail(im) for im in images])
    m = np.stack([twins.thumbnail(im.transpose(Image.FLIP_LEFT_RIGHT)) for im in images])
    df = pd.DataFrame({"dataset": "toy", "path": list("abcde")})
    plain = twins.twin_groups(df, 0.98, thumbs=t)
    assert "e" not in plain  # plain NCC cannot see a mirror copy
    groups = twins.twin_groups(df, 0.98, thumbs=t, mirrors=m)
    assert groups["b"] == groups["e"]
    assert "d" not in groups  # a symmetric image is not its own twin
    assert set(map(tuple, twins.mirror_pairs(t, m, 0.98).to_numpy())) == {(1, 4)}

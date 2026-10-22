"""T13: preprocessing and the cache's row check (no model download needed)."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from leakage import embed


def test_to_tensor_keeps_whole_image():
    im = Image.new("L", (32, 48), 200)
    im.paste(0, (0, 0, 32, 4))  # a dark top border must survive: no centre crop
    x = embed.to_tensor(im)
    assert x.shape == (3, 224, 224)
    assert x[:, :5].mean() < x[:, 100:].mean()


def test_cache_refuses_other_rows(tmp_path):
    df = pd.DataFrame({"path": ["a.jpg", "b.jpg"]})
    out = embed.cache_path("toy", root=tmp_path)
    out.parent.mkdir(parents=True)
    emb = np.ones((2, embed.DIM), np.float32)
    np.savez(out, emb=emb, paths=np.asarray(df.path, dtype=str), revision=embed.REVISION)
    assert (embed.load_embeddings(df, "toy", root=tmp_path) == emb).all()
    with pytest.raises(ValueError):
        embed.load_embeddings(df.iloc[::-1], "toy", root=tmp_path)


def test_cache_subset_is_taken_by_path(tmp_path):
    df = pd.DataFrame({"path": ["a.jpg", "b.jpg", "c.jpg"]})
    out = embed.cache_path("toy", root=tmp_path)
    out.parent.mkdir(parents=True)
    emb = np.arange(3 * embed.DIM, dtype=np.float32).reshape(3, embed.DIM)
    np.savez(out, emb=emb, paths=np.asarray(df.path, dtype=str), revision=embed.REVISION)
    sub = df.iloc[[2, 0]]
    assert (embed.load_embeddings(sub, "toy", root=tmp_path, subset=True) == emb[[2, 0]]).all()
    with pytest.raises(ValueError):
        embed.load_embeddings(sub, "toy", root=tmp_path)  # a share only when asked for
    with pytest.raises(ValueError):
        embed.load_embeddings(pd.DataFrame({"path": ["a.jpg", "z.jpg"]}), "toy", root=tmp_path, subset=True)

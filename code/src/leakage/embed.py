"""T13: DINOv2-S/14 [CLS] embeddings, cached to disk with the rows they belong to.

Model: facebook/dinov2-small on Hugging Face, pinned to one revision so every
machine loads the same weights. The embedding is the [CLS] token of the last
layer after the final layer norm (Dinov2Model's pooler_output, which equals
last_hidden_state[:, 0]); 384 numbers per image.

Preprocessing (decided 18 Oct 2026): every image is converted to RGB and
resized to 224 x 224 with bicubic interpolation, then normalised with
ImageNet's mean and standard deviation. Unlike the model's default processor,
nothing is centre-cropped, so the border-tint shortcut of E2a stays fully
visible to the model.

Each cache is one .npz file holding the array and the exact list of paths it
was computed for; load_embeddings() refuses an array whose paths differ from
the table it is asked for. Inference runs in float32 with a fixed batch size,
so a re-run on the same machine gives identical values. CPU and GPU results
agree only to about 1e-5, so compare across machines with np.allclose.
"""
from pathlib import Path

import numpy as np
import torch

from . import data

MODEL_ID = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"  # main as of 18 Oct 2026 (last changed 6 Sep 2023)
SIZE = 224
DIM = 384
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_model(device=None):
    from transformers import AutoModel

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(MODEL_ID, revision=REVISION, dtype=torch.float32)
    return model.eval().to(device)


def to_tensor(image):
    """A PIL image as a normalised 3 x 224 x 224 float32 tensor."""
    from PIL import Image

    im = image.convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1)
    return (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]


@torch.no_grad()
def embed_images(images, model=None, batch_size=64, progress=False):
    """Embed an iterable of PIL images; returns an N x 384 float32 array in the same order."""
    model = model or load_model()
    device = next(model.parameters()).device
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    out, batch, done = [], [], 0

    def flush():
        x = torch.stack(batch).to(device)
        out.append(model(pixel_values=x).pooler_output.float().cpu().numpy())
        batch.clear()

    for im in images:
        batch.append(to_tensor(im))
        if len(batch) == batch_size:
            flush()
            done += batch_size
            if progress and done % (batch_size * 50) == 0:
                print(f"  {done} images", flush=True)
    if batch:
        flush()
    return np.concatenate(out) if out else np.zeros((0, DIM), np.float32)


def cache_path(name, variant="plain", root=None):
    return data.resolve_root(root) / "interim/embeddings" / f"{name}__{variant}.npz"


def embed_table(df, name, variant="plain", images=None, model=None, root=None, batch_size=64):
    """Embed every row of a loader table and save it to data/interim/embeddings.

    images: optional iterable of PIL images in row order, for transformed or
    tinted variants (T14, T22); by default each row's file is read as is.
    Returns the array.
    """
    model = model or load_model()
    if images is None:
        images = (data.read_image(p, root) for p in df.path)
    emb = embed_images(images, model, batch_size=batch_size, progress=True)
    assert emb.shape == (len(df), DIM), emb.shape
    out = cache_path(name, variant, root)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, emb=emb, paths=np.asarray(df.path, dtype=str), model=MODEL_ID,
             revision=REVISION, variant=variant, size=SIZE, batch_size=batch_size,
             device=str(next(model.parameters()).device),
             torch_version=torch.__version__)
    return emb


def load_embeddings(df, name, variant="plain", root=None, subset=False):
    """The cached array for a loader table, after checking it was made for these exact rows.

    subset=True (dry runs on a share of the table): take each row's embedding
    from the full cache by path, refusing if any row is missing from it.
    """
    with np.load(cache_path(name, variant, root)) as z:
        paths, emb = z["paths"], z["emb"]
        if str(z["revision"]) != REVISION:
            raise ValueError(f"{name}__{variant}: made with revision {z['revision']}, not {REVISION}")
    want = np.asarray(df.path, dtype=str)
    if len(paths) == len(want) and (paths == want).all():
        return emb
    if subset:
        index = {p: i for i, p in enumerate(paths)}
        missing = [p for p in want if p not in index]
        if not missing:
            return emb[[index[p] for p in want]]
    raise ValueError(f"{name}__{variant}: cached rows differ from the table; re-embed")


# Planted copies and tinted images (T22) ----------------------------------------
#
# Cheap learners on a planted design need embeddings of images that are not
# files: transformed copies (E1, E2b controls) and border-tinted images (E2a).
# T22 embeds every such image a config's replicates use, on the T4, into one
# store per config, data/interim/embeddings/<dataset>__items_<config>.npz.
# A store holds the embeddings with one key per image (item_key), plus the
# fingerprint of each replicate's design, so a run can refuse a store made
# for another design instead of silently looking up the wrong rows.

def item_key(item):
    """A string naming exactly which pixels an Item is: file, copy transform and seed, tint.

    Two Items with the same key give the same image, so they share an embedding.
    alpha is written with repr, so a float that differs in its last bit gets another key.
    """
    if not item.transform and item.tint_alpha == 0:
        return item.path
    seed = int(item.seed) if item.transform else 0
    alpha = float(item.tint_alpha)
    label = int(item.tint_label) if alpha > 0 else -1
    return f"{item.path}|{item.transform}|{seed}|{alpha!r}|{label}"


def item_from_key(key, label=0):
    """The Item a non-plain key names (the label does not change the pixels, so any will do)."""
    from .learners import Item

    path, transform, seed, alpha, tint_label = key.rsplit("|", 4)
    return Item(path, label, transform=transform, seed=int(seed), tint_alpha=float(alpha),
                tint_label=int(tint_label))


def item_store_path(name, config_name, root=None):
    return data.resolve_root(root) / "interim/embeddings" / f"{name}__items_{config_name}.npz"


def save_item_store(path, keys, emb, **meta):
    """Save a T22 store: N keys, an N x 384 array, and metadata (stored as JSON)."""
    import json

    keys = np.asarray(keys, dtype=str)
    assert emb.shape == (len(keys), DIM), (emb.shape, len(keys))
    assert len(set(keys)) == len(keys), "duplicate keys in an item store"
    assert np.isfinite(emb).all(), "non-finite values in the embeddings"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, emb=emb.astype(np.float32), keys=keys, revision=REVISION, model=MODEL_ID,
             meta=json.dumps(meta, sort_keys=True))
    tmp.replace(path)


def load_item_store(path):
    """(dict key -> row, N x 384 array, metadata) of a T22 store, after checking the model revision."""
    import json

    with np.load(path) as z:
        if str(z["revision"]) != REVISION:
            raise ValueError(f"{path.name}: made with revision {z['revision']}, not {REVISION}")
        keys, emb, meta = z["keys"], z["emb"], json.loads(str(z["meta"]))
    if emb.shape != (len(keys), DIM):
        raise ValueError(f"{path.name}: {emb.shape} embeddings for {len(keys)} keys")
    return {k: i for i, k in enumerate(keys)}, emb, meta


@torch.no_grad()
def embed_items(items, colours=None, model=None, batch_size=64, num_workers=2, progress=False, root=None):
    """Embed Items (planted copies, tinted images) in order: N x 384 float32.

    The pixels are built exactly as the fine-tuned learners build them
    (learners.ImageItems: read, copy transform, tint), then preprocessed as in
    embed_images. Workers only build images; batches keep the items' order.
    """
    from torch.utils.data import DataLoader

    from .learners import ImageItems

    model = model or load_model()
    device = next(model.parameters()).device
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    loader = DataLoader(ImageItems(list(items), tf=to_tensor, colours=colours, root=root),
                        batch_size=batch_size, shuffle=False, num_workers=num_workers)
    out = []
    for b, (x, _) in enumerate(loader):
        out.append(model(pixel_values=x.to(device)).pooler_output.float().cpu().numpy())
        if progress and (b + 1) % 200 == 0:
            print(f"  {(b + 1) * batch_size} images", flush=True)
    return np.concatenate(out) if out else np.zeros((0, DIM), np.float32)

"""T15: the four learners, from one that memorises by construction to one that barely can.

Cheap learners, on cached DINOv2 embeddings (laptop CPU):
- 1-NN: cosine nearest neighbour; ties go to the lower training row.
- Linear probe: standardised features, logistic regression with balanced
  class weights.

Fine-tuned learners (Colab T4 only):
- Networks: ImageNet ResNet-50 (torchvision weights IMAGENET1K_V1, the
  classic "pretrained=True" weights) for brain MRI and PlantVillage; for
  CIFAR-10 a ResNet-18 trained from scratch with a 3x3 first convolution and
  no max-pool.
- FT-std: 12 epochs with augmentation and weight decay (CIFAR-10's epoch
  count is fixed at registration; 30 until then).
- FT-mem: the same networks, 30 epochs, no augmentation, no weight decay.
- SGD with momentum 0.9 and a cosine learning-rate schedule; mixed precision
  on the GPU.

Reproducibility (PyTorch's "Reproducibility" notes): every seed is set,
deterministic algorithms are required, cuDNN benchmarking is off, and each
epoch's shuffling and augmentation come from a generator seeded by (seed,
epoch). A checkpoint after every epoch holds the model, optimiser,
scheduler, AMP scaler and the RNG states, so a run that resumes from it
continues exactly as an uninterrupted run would. f+ and f- with the same
seed start from the same weights and, having training sets of equal size,
are shuffled by the same permutation.
"""
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from . import data, plant
from .embed import MEAN, STD

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


# Cheap learners ---------------------------------------------------------------

def one_nn(train_emb, train_labels, test_emb, block=4096):
    """Cosine 1-NN: the label of the most similar training embedding."""
    tr = train_emb / np.linalg.norm(train_emb, axis=1, keepdims=True)
    te = test_emb / np.linalg.norm(test_emb, axis=1, keepdims=True)
    labels = np.asarray(train_labels)
    pred = [labels[(te[s:s + block] @ tr.T).argmax(axis=1)] for s in range(0, len(te), block)]
    return np.concatenate(pred)


def linear_probe(train_emb, train_labels, test_emb, seed=0):
    """Balanced logistic regression on standardised embeddings: (predictions, class probabilities)."""
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(train_emb)
    probe = plant.fit_probe(scaler.transform(train_emb), train_labels, seed)
    proba = probe.predict_proba(scaler.transform(test_emb))
    return probe.classes_[proba.argmax(axis=1)], proba


# Fine-tuning -----------------------------------------------------------------

@dataclass
class Recipe:
    arch: str            # "resnet50" (ImageNet start) or "resnet18_cifar" (from scratch)
    epochs: int
    augment: bool
    weight_decay: float
    lr: float
    batch_size: int
    image_size: int
    amp: bool = True
    num_workers: int = 2


def recipe(name, dataset):
    """FT-std or FT-mem for a dataset family ("cifar10" or anything else)."""
    cifar = dataset.startswith("cifar10")
    base = (dict(arch="resnet18_cifar", lr=0.1, batch_size=128, image_size=32) if cifar else
            dict(arch="resnet50", lr=0.01, batch_size=64, image_size=224))
    if name == "ft_std":
        return Recipe(epochs=30 if cifar else 12, augment=True, weight_decay=5e-4, **base)
    if name == "ft_mem":
        return Recipe(epochs=30, augment=False, weight_decay=0.0, **base)
    raise ValueError(name)


class GlobalAvgPool(nn.Module):
    """Same output as AdaptiveAvgPool2d(1), but its CUDA backward is deterministic.

    PyTorch's deterministic mode raises an error on AdaptiveAvgPool2d's CUDA
    backward, which every torchvision ResNet uses; a plain mean avoids it.
    """

    def forward(self, x):
        return x.mean(dim=(2, 3), keepdim=True)


def build_model(arch, n_classes):
    import torchvision

    if arch == "resnet50":
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    elif arch == "resnet18_cifar":
        m = torchvision.models.resnet18(weights=None, num_classes=n_classes)
        m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()
    else:
        raise ValueError(arch)
    m.avgpool = GlobalAvgPool()
    return m


def image_transform(r, train):
    from torchvision import transforms as T

    norm = [T.ToTensor(), T.Normalize(MEAN, STD)]
    if not (train and r.augment):
        return T.Compose([T.Resize((r.image_size, r.image_size)), *norm])
    if r.arch == "resnet18_cifar":
        return T.Compose([T.Resize((32, 32)), T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), *norm])
    return T.Compose([T.RandomResizedCrop(r.image_size, scale=(0.7, 1.0)), T.RandomHorizontalFlip(),
                      T.RandomRotation(10), T.ColorJitter(0.2, 0.2), *norm])


@dataclass
class Item:
    """One training or test image: a file, optionally a planted copy, optionally tinted."""
    path: str
    label: int
    transform: str = ""   # planted-copy transform ("" for the image as is)
    seed: int = 0
    tint_alpha: float = 0.0
    tint_label: int = -1  # class whose colour tints the border (its true class)


class ImageItems(Dataset):
    def __init__(self, items, tf, colours=None, root=None):
        self.items, self.tf, self.colours, self.root = items, tf, colours, root

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        it = self.items[k]
        im = data.read_image(it.path, self.root).convert("RGB")
        if it.transform:
            im = plant.make_copy(im, it.transform, it.seed)
        if it.tint_alpha > 0:
            im = plant.tint(im, it.tint_label, it.tint_alpha, self.colours)
        return self.tf(im), it.label


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def _worker_init(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def _loader(ds, r, shuffle, seed, epoch):
    g = torch.Generator()
    g.manual_seed(seed * 100_003 + epoch)  # each epoch's order and augmentation draws
    return DataLoader(ds, batch_size=r.batch_size, shuffle=shuffle, generator=g,
                      num_workers=r.num_workers, worker_init_fn=_worker_init,
                      persistent_workers=False, drop_last=False)


@dataclass
class FitResult:
    model: nn.Module
    epochs_run: list = field(default_factory=list)
    losses: list = field(default_factory=list)


def device_name(device=None):
    """The GPU a model trains on (e.g. "Tesla T4"), or "cpu"; stored with every fine-tuned model."""
    device = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return torch.cuda.get_device_name(torch.device(device)) if device.startswith("cuda") else "cpu"


def fit(train_items, n_classes, r, seed, checkpoint=None, device=None, colours=None,
        root=None, stop_after=None, fingerprint=None, log=None):
    """Train a network; resumes from `checkpoint` (a file path) if it exists.

    stop_after: stop once this many epochs are done (to test resuming).
    fingerprint: any string identifying the run; a checkpoint saved under a
    different fingerprint is refused rather than silently resumed.
    log: a name to print with one progress line per epoch (None prints nothing).
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = r.amp and device.startswith("cuda")
    seed_everything(seed)
    model = build_model(r.arch, n_classes).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=r.lr, momentum=0.9, weight_decay=r.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=r.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ds = ImageItems(train_items, image_transform(r, train=True), colours, root)
    result, start = FitResult(model), 0

    if checkpoint and Path(checkpoint).exists():
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)  # RNG states must stay on the CPU
        if ck.get("fingerprint") != fingerprint:
            raise ValueError(f"{checkpoint} belongs to a different run; delete it to start over")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        torch.set_rng_state(ck["rng_torch"])
        if ck["rng_cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        np.random.set_state(ck["rng_numpy"])
        random.setstate(ck["rng_python"])
        start, result.losses = ck["epoch"], ck["losses"]
        if log:
            print(f"{log}: resuming after epoch {start} of {r.epochs}", flush=True)

    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(start, r.epochs):
        if stop_after is not None and epoch >= stop_after:
            break
        model.train()
        total, n, t0 = 0.0, 0, time.time()
        for x, y in _loader(ds, r, True, seed, epoch):
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total, n = total + loss.item() * len(y), n + len(y)
        sched.step()
        result.losses.append(total / max(n, 1))
        result.epochs_run.append(epoch)
        if log:
            print(f"{log}: epoch {epoch + 1}/{r.epochs}, loss {result.losses[-1]:.4f}, "
                  f"{time.time() - t0:.0f} s", flush=True)
        if checkpoint:
            tmp = Path(str(checkpoint) + ".tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                        "rng_torch": torch.get_rng_state(),
                        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                        "rng_numpy": np.random.get_state(), "rng_python": random.getstate(),
                        "epoch": epoch + 1, "losses": result.losses, "fingerprint": fingerprint}, tmp)
            os.replace(tmp, checkpoint)  # never leave a half-written checkpoint
    return result


@torch.no_grad()
def predict(model, items, r, device=None, colours=None, root=None):
    """Per-image (predicted label, class probabilities) for a list of Items."""
    device = device or next(model.parameters()).device
    model.eval()
    ds = ImageItems(items, image_transform(r, train=False), colours, root)
    probs = []
    for x, _ in _loader(ds, r, False, 0, 0):
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=r.amp and str(device).startswith("cuda")):
            probs.append(torch.softmax(model(x.to(device)).float(), dim=1).cpu().numpy())
    p = np.concatenate(probs)
    return p.argmax(axis=1), p

"""T15: same seed, same predictions; a resumed run equals an uninterrupted one.

Runs a tiny CIFAR-style ResNet-18 on the CPU, or on the GPU with
LEAKAGE_TEST_DEVICE=cuda (run that on the Colab T4 before the pilot, T26,
because GPU kernels differ). Not on the laptop's MX450: like other GTX 16xx-class
(TU117) chips it returns NaN from some float16 convolutions (seen 18 Oct 2026
with a batch of 8), so mixed-precision training only runs on the T4.
"""
import dataclasses
import os

import numpy as np
import pytest
from PIL import Image

from leakage import learners

DEVICE = os.environ.get("LEAKAGE_TEST_DEVICE", "cpu")


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    root = tmp_path_factory.mktemp("toy")
    rng = np.random.default_rng(0)
    items = []
    for k in range(48):
        label = k % 3
        a = rng.integers(0, 120, (32, 32, 3), dtype=np.uint8)
        a[..., label] += 120  # a learnable colour cue
        Image.fromarray(a).save(root / f"{k}.png")
        items.append(learners.Item(f"{k}.png", label))
    copies = [learners.Item("0.png", 0, transform="jpeg", seed=5),
              learners.Item("1.png", 1, tint_alpha=0.5, tint_label=1)]
    return root, items[:40] + copies, items[40:]


def tiny(workers=0):
    r = learners.recipe("ft_std", "cifar10")
    return dataclasses.replace(r, epochs=2, batch_size=16, num_workers=workers, lr=0.01)  # 0.1 diverges on 40 images


def run(toy, r, seed=3, **kw):
    root, train, test = toy
    from leakage import plant
    res = learners.fit(train, 3, r, seed, device=DEVICE, root=root, colours=plant.class_colours(3), **kw)
    return learners.predict(res.model, test, r, device=DEVICE, root=root)


@pytest.mark.parametrize("workers", [0, 2])
def test_same_seed_same_predictions(toy, workers):
    r = tiny(workers)
    (p1, q1), (p2, q2) = run(toy, r), run(toy, r)
    assert (p1 == p2).all() and np.array_equal(q1, q2)
    _, q3 = run(toy, r, seed=4)
    assert not np.array_equal(q1, q3)  # the seed matters


def test_resume_matches_uninterrupted(toy, tmp_path):
    r = tiny()
    _, full = run(toy, r)
    ck = tmp_path / "ck.pt"
    run(toy, r, checkpoint=ck, stop_after=1)  # "the browser closed" after epoch 1
    _, resumed = run(toy, r, checkpoint=ck)
    assert np.array_equal(full, resumed)


def test_cheap_learners():
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(3, 16))
    y = np.repeat(np.arange(3), 30)
    x = centres[y] + 0.1 * rng.normal(size=(90, 16))
    assert (learners.one_nn(x, y, x) == y).all()  # a training image is its own neighbour
    pred, proba = learners.linear_probe(x, y, x)
    assert (pred == y).mean() > 0.95 and proba.shape == (90, 3)
    p1, _ = learners.linear_probe(x, y, x, seed=1)
    assert (learners.linear_probe(x, y, x, seed=1)[0] == p1).all()


def test_resnet50_training_step_is_repeatable(monkeypatch):
    # The ResNet-50 path (brain MRI, PlantVillage) has a max-pool the CIFAR ResNet-18 lacks, so check it too:
    # on the T4 this catches a GPU kernel that refuses deterministic mode before a pilot run starts.
    import torch
    import torchvision

    real = torchvision.models.resnet50
    monkeypatch.setattr(torchvision.models, "resnet50", lambda weights=None, **kw: real(weights=None, **kw))
    use_amp = DEVICE.startswith("cuda")

    def step():
        learners.seed_everything(7)
        m = learners.build_model("resnet50", 4).to(DEVICE)
        x = torch.randn(4, 3, 224, 224, device=DEVICE)
        y = torch.tensor([0, 1, 2, 3], device=DEVICE)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            loss = torch.nn.CrossEntropyLoss()(m(x), y)
        loss.backward()
        return torch.cat([p.grad.flatten().float().cpu() for p in m.parameters() if p.grad is not None])

    g1, g2 = step(), step()
    assert torch.isfinite(g1).all() and torch.equal(g1, g2)

"""T22: embed every planted copy and tinted image the cheap learners need.

Run on a Colab T4 (see code/notebooks/T22_embed_items.ipynb), after T13's
plain embeddings are in data/interim/embeddings/:
    python code/scripts/t22_embed_items.py --list          # count the images per config (CPU, no model)
    python code/scripts/t22_embed_items.py                 # embed and save one store per config
    python code/scripts/t22_embed_items.py --check 64      # re-embed 64 random images per store, compare
    python code/scripts/t22_embed_items.py --check 16 --device cpu   # the same on the CPU (agree to ~1e-5)

For each config with a planted design (E1, E2a, E2b) it rebuilds every
replicate exactly as the runner does (same seeds, same checks), collects the
images that are not plain files (transformed copies for f+ and f-, and on
E2a every tinted training and test image), embeds each once, and writes
data/interim/embeddings/<dataset>__items_<config>.npz with the embeddings,
one key per image, and each replicate's design fingerprint. The runner reads
the store and refuses it if a replicate's design differs. Also writes
results/tables/t22_items.csv (or t22_items_check.csv).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/src"))
from leakage import embed, runner  # noqa: E402

CONFIGS = ["e1_brain_mri_easy", "e1_brain_mri_random", "e1_brain_mri_hard",
           "e1_cifar10_easy", "e1_cifar10_random", "e1_cifar10_hard",
           "e2a_cifar10_tintnone", "e2a_cifar10_tint0.6", "e2a_cifar10_tint0.8", "e2a_cifar10_tint0.95",
           "e2b_plantvillage_color", "e2b_plantvillage_segmented"]


ap = argparse.ArgumentParser()
ap.add_argument("--configs", nargs="*", default=CONFIGS)
ap.add_argument("--list", action="store_true", help="only count the images per config")
ap.add_argument("--check", type=int, metavar="N", help="re-embed N random images per store and compare")
ap.add_argument("--device", help="cuda or cpu (default: cuda when there is one)")
args = ap.parse_args()

commit, dirty = runner.git_state()
if not (args.list or args.check) and (dirty or commit == "unknown") and os.environ.get("LEAKAGE_ALLOW_DIRTY") != "1":
    raise SystemExit("code is uncommitted or not in git; commit it first, so each store names its code")

model, gpu = None, "none"
if not args.list:
    model = embed.load_model(args.device)
    dev = str(next(model.parameters()).device)
    gpu = torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu"
    print(f"device {dev} ({gpu})")

# --list saves every replicate's design fingerprint; the embedding run compares with it, so a
# machine that builds other designs (other twin groups, other difficulty scores) stops before
# spending GPU time instead of embedding images no run will ask for.
DESIGNS_FILE = ROOT / "results/tables/t22_designs.json"
expected = json.loads(DESIGNS_FILE.read_text()) if DESIGNS_FILE.exists() and not args.list else {}
listed = {}

rows = []
for name in args.configs:
    cfg = json.loads((ROOT / f"code/configs/{name}.json").read_text())
    t0 = time.time()
    if args.check:
        path = embed.item_store_path(cfg["dataset"], name)
        index, emb, meta = embed.load_item_store(path)
        keys = sorted(index)
        rng = np.random.default_rng(0)
        pick = [keys[i] for i in np.sort(rng.choice(len(keys), size=min(args.check, len(keys)), replace=False))]
        colours = np.asarray(meta["colours"], np.uint8)
        again = embed.embed_items([embed.item_from_key(k) for k in pick], colours, model)
        saved = emb[[index[k] for k in pick]]
        diff = float(np.abs(saved - again).max())
        same_device = (gpu == "cpu") == (meta["device"] == "cpu")
        ok = diff <= (1e-5 if same_device else 1e-4)
        print(f"{name}: {len(pick)} images re-embedded on {gpu}, max abs diff {diff:.1e} -> {'ok' if ok else 'MISMATCH'}")
        rows.append({"config": name, "checked": len(pick), "device": gpu, "stored_on": meta["device"],
                     "max_abs_diff": diff, "ok": ok})
        continue

    items, digests, alpha, tint_acc, colours = runner.variant_items(cfg)
    kinds = pd.Series(["tinted copy" if it.transform and it.tint_alpha else "copy" if it.transform
                       else "tinted image" for it in items.values()]).value_counts().to_dict()
    print(f"{name}: {len(items)} images to embed {kinds} alpha={alpha} probe={tint_acc}", flush=True)
    row = {"config": name, "dataset": cfg["dataset"], "images": len(items), "replicates": len(digests),
           "tint_alpha": alpha, "tint_probe_accuracy": tint_acc, **{f"n_{k}": v for k, v in kinds.items()}}
    if args.list:
        rows.append(row)
        listed[name] = digests
        continue
    if name in expected and expected[name] != digests:
        bad = sorted(k for k in digests if expected[name].get(k) != digests[k])
        raise SystemExit(f"{name}: replicates {bad} differ from the designs in {DESIGNS_FILE.name}; "
                         "stopping before embedding (are the twin caches and data the same?)")
    print(f"  designs match {DESIGNS_FILE.name}" if name in expected else f"  (no saved designs for {name})")
    keys = list(items)
    emb = embed.embed_items([items[k] for k in keys], colours, model, progress=True)
    path = embed.item_store_path(cfg["dataset"], name)
    embed.save_item_store(path, keys, emb, config=cfg, designs=digests, tint_alpha=alpha,
                          tint_probe_accuracy=tint_acc, colours=colours.tolist(), git_commit=commit,
                          code_hash=runner.code_hash(), device=gpu, torch_version=torch.__version__)
    # Read it back the way the runner will, before calling it done.
    index, back, meta = embed.load_item_store(path)
    assert len(index) == len(keys) and np.array_equal(back[[index[k] for k in keys]], emb)
    assert meta["designs"] == digests
    row |= {"file": path.name, "device": gpu, "seconds": round(time.time() - t0)}
    rows.append(row)
    print(f"  saved {path.name}: {emb.shape} in {time.time() - t0:.0f} s", flush=True)

table = pd.DataFrame(rows)
out = ROOT / "results/tables" / ("t22_items_check.csv" if args.check else "t22_items.csv")
if args.list:
    out = out.with_name("t22_items_list.csv")
    saved = json.loads(DESIGNS_FILE.read_text()) if DESIGNS_FILE.exists() else {}
    DESIGNS_FILE.parent.mkdir(parents=True, exist_ok=True)
    DESIGNS_FILE.write_text(json.dumps(saved | listed, indent=1, sort_keys=True) + "\n")
out.parent.mkdir(parents=True, exist_ok=True)
table.to_csv(out, index=False)
print(table.to_string(index=False))
if args.check and not table.ok.all():
    raise SystemExit("some re-embedded images differ from the store")

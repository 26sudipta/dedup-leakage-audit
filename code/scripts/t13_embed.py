"""T13: cache DINOv2-S/14 embeddings for every dataset the experiments use.

Run on a Colab T4 (see code/notebooks/T13_embeddings.ipynb):
    python code/scripts/t13_embed.py            # embed and save
    python code/scripts/t13_embed.py --check    # embed again, compare with the saved arrays
Writes data/interim/embeddings/<name>__plain.npz, one per table below, and
results/tables/t13_embeddings.csv (shape, device, and the re-run check).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/src"))
from leakage import data, embed  # noqa: E402

TABLES = {
    "cifar10": data.load_cifar10,
    "brain_mri_v2": lambda: data.load_brain_mri(2),
    "plantvillage_color": lambda: data.load_plantvillage("color"),
    "plantvillage_segmented": lambda: data.load_plantvillage("segmented"),
}

ap = argparse.ArgumentParser()
ap.add_argument("--check", action="store_true", help="re-embed and compare with the saved arrays")
ap.add_argument("--only", nargs="*", default=list(TABLES), help="subset of " + ", ".join(TABLES))
args = ap.parse_args()

model = embed.load_model()
device = str(next(model.parameters()).device)
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
print(f"device {device} ({gpu})")
rows = []
for name in args.only:
    df = TABLES[name]()
    t0 = time.time()
    if args.check:
        saved = embed.load_embeddings(df, name)
        again = embed.embed_images((data.read_image(p) for p in df.path), model, progress=True)
        same = bool(np.array_equal(saved, again))
        print(f"{name}: re-run identical: {same} (max abs diff {np.abs(saved - again).max():.2e})")
        rows.append({"name": name, "rows": len(df), "check": "identical" if same else "DIFFERENT",
                     "gpu": gpu, "seconds": round(time.time() - t0)})
    else:
        emb = embed.embed_table(df, name, model=model)
        print(f"{name}: {emb.shape} in {time.time() - t0:.0f} s")
        rows.append({"name": name, "rows": emb.shape[0], "dim": emb.shape[1], "gpu": gpu,
                     "seconds": round(time.time() - t0)})
out = ROOT / "results/tables" / ("t13_embeddings_check.csv" if args.check else "t13_embeddings.csv")
out.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out, index=False)
print(pd.DataFrame(rows).to_string(index=False))

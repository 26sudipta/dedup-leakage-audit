"""T21: two extra detector checks on brain-MRI version 2's official split.

Run from the project root:  .venv/bin/python code/scripts/t21_extra_checks.py

1. Orientations. Plain NCC cannot see a flipped or rotated copy. For every
   test image, its best match among the training images is taken under each
   of the 8 orientations (the 4 rotations, each with and without a
   left-right mirror), and test images are counted at 0.98 for: plain only,
   plain or mirrored (what the configs use, "twin_mirror": true), and any of
   the 8.
2. Patients. The glioma, meningioma and pituitary images of the Kaggle
   dataset come partly from figshare (Cheng et al.), whose slices carry a
   patient ID (T09). Each Kaggle image is matched to its most similar figshare
   slice (NCC of the same thumbnails, plain or mirrored); a match at or above
   0.98 with the same class makes the image traceable and gives it that
   slice's patient. Then: how many traceable test images have a patient with
   a traceable training image, and how many of those are clean test images
   under E3's twin groups (a leak the twin search cannot see, because
   different slices of one patient are different pictures). Matching without
   mirrors, as the anchor did, must reproduce its 192 of 201 traceable test
   images sharing a patient with training.

Writes
    results/tables/t21_orientations.csv     test images flagged per orientation set
    results/tables/t21_figshare_match.csv   each Kaggle image's best figshare slice, NCC, patient
    results/tables/t21_patient_overlap.csv  the patient-level counts
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/src"))
from leakage import data, runner, twins  # noqa: E402

THRESHOLD = 0.98
OUT = ROOT / "results/tables"
# The 8 orientations: rotate by 0/90/180/270 degrees, with or without a left-right mirror first.
ORIENTATIONS = {f"{'mirror+' if m else ''}rot{r}": (m, r) for m in (False, True) for r in (0, 90, 180, 270)}


def oriented_thumbnails(images, mirror, rot):
    out = []
    for im in images:
        if mirror:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        if rot:
            im = im.rotate(rot, expand=True)
        out.append(twins.thumbnail(im))
    return np.stack(out)


def main():
    cfg = json.loads((ROOT / "code/configs/e3_brain_mri.json").read_text())
    df = runner.load_table(cfg)  # E3's twin groups: 0.98, mirrors joined, MD5
    train, test = df[df.split == "train"], df[df.split == "test"]
    assert (len(train), len(test)) == (5600, 1600), (len(train), len(test))
    leaked_e3 = test.group_id.isin(set(train.group_id)).to_numpy()
    print(f"E3 twin groups: {leaked_e3.sum()} of {len(test)} test images leaked")

    # 1. Orientations ---------------------------------------------------------
    all_th = twins.thumbnails(df)
    is_train = (df.split == "train").to_numpy()
    train_th, test_th = all_th[is_train], all_th[~is_train]
    test_im = [data.read_image(p) for p in test.path]
    best = {}
    for name, (m, r) in ORIENTATIONS.items():
        th = test_th if name == "rot0" else oriented_thumbnails(test_im, m, r)
        best[name] = twins.best_match(th, train_th)[1]
    best = pd.DataFrame(best)
    sets = {"plain": ["rot0"], "plain or mirrored": ["rot0", "mirror+rot0"], "any of 8": list(ORIENTATIONS)}
    rows = [{"orientations": k, "threshold": THRESHOLD, "test_flagged": int((best[v].max(axis=1) >= THRESHOLD).sum()),
             "of": len(test)} for k, v in sets.items()]
    rows += [{"orientations": f"only {k}", "threshold": THRESHOLD, "test_flagged": int((best[k] >= THRESHOLD).sum()),
              "of": len(test)} for k in ORIENTATIONS]
    orient = pd.DataFrame(rows)
    flagged_mirror = (best[sets["plain or mirrored"]].max(axis=1) >= THRESHOLD).to_numpy()
    # Guardrail: the configs' groups must flag every test image this check flags as plain or mirrored.
    # (The groups can flag more: MD5 copies and chains through other images.)
    missing = int((flagged_mirror & ~leaked_e3).sum())
    assert missing == 0, f"{missing} test images have a mirrored or plain twin but are clean in E3's groups"
    print(orient.to_string(index=False))

    # 2. Patients ---------------------------------------------------------------
    fig = data.load_figshare()
    assert len(fig) == 3064 and fig.pid.nunique() == 233
    fig_im = [data.read_image(p) for p in fig.path]
    fig_th = twins.thumbnails(fig)
    fig_mirror = oriented_thumbnails(fig_im, True, 0)
    kag = df[df["class"] != "notumor"].copy()  # figshare has no tumour-free slices
    kag_th = all_th[(df["class"] != "notumor").to_numpy()]
    i_plain, s_plain = twins.best_match(kag_th, fig_th)
    i_mirr, s_mirr = twins.best_match(kag_th, fig_mirror)
    use_mirror = s_mirr > s_plain
    kag["fig_index"] = np.where(use_mirror, i_mirr, i_plain)
    kag["fig_ncc"] = np.where(use_mirror, s_mirr, s_plain)
    kag["fig_mirrored"] = use_mirror
    kag["fig_file"] = fig.path.str.rsplit("/", n=1).str[-1].to_numpy()[kag.fig_index]
    kag["fig_class"] = fig["class"].to_numpy()[kag.fig_index]
    kag["pid"] = fig.pid.to_numpy()[kag.fig_index]
    kag["traceable"] = (kag.fig_ncc >= THRESHOLD) & (kag.fig_class == kag["class"])
    kag["class_disagrees"] = (kag.fig_ncc >= THRESHOLD) & (kag.fig_class != kag["class"])
    kag.loc[~kag.traceable, "pid"] = ""
    kag["e3_leaked"] = kag.path.map(dict(zip(test.path, leaked_e3))).fillna(False).astype(bool)

    tr_k, te_k = kag[(kag.split == "train") & kag.traceable], kag[(kag.split == "test") & kag.traceable]
    shared = set(tr_k.pid) & set(te_k.pid)
    te_shared = te_k[te_k.pid.isin(shared)]
    counts = [
        ("Kaggle tumour images (glioma, meningioma, pituitary)", len(kag)),
        ("  traceable to figshare (NCC >= 0.98, same class)", int(kag.traceable.sum())),
        ("  matched at >= 0.98 but to another class", int(kag.class_disagrees.sum())),
        ("  matched only as a mirror image", int((kag.traceable & kag.fig_mirrored).sum())),
        ("traceable training images", len(tr_k)),
        ("traceable test images", len(te_k)),
        ("patients among traceable training images", tr_k.pid.nunique()),
        ("patients among traceable test images", te_k.pid.nunique()),
        ("patients in both training and test", len(shared)),
        ("traceable test images whose patient is in training", len(te_shared)),
        ("  of them leaked under E3's twin groups", int(te_shared.e3_leaked.sum())),
        ("  of them clean under E3's twin groups (patient-level leak only)", int((~te_shared.e3_leaked).sum())),
        ("E3 clean test images", int((~leaked_e3).sum())),
        ("E3 clean test images that are traceable", int((~te_k.e3_leaked).sum())),
    ]
    # The anchor matched without mirrors; doing the same must give its 192 of 201.
    plain = kag[kag.traceable & ~kag.fig_mirrored]
    pl_tr, pl_te = plain[plain.split == "train"], plain[plain.split == "test"]
    counts += [
        ("plain matches only (the anchor's method): traceable test images", len(pl_te)),
        ("  of them sharing a patient with plain-matched training images (anchor: 192 of 201)",
         int(pl_te.pid.isin(set(pl_tr.pid)).sum())),
    ]
    for cls in ("glioma", "meningioma", "pituitary"):
        c = te_shared[te_shared["class"] == cls]
        counts.append((f"  {cls}: test images whose patient is in training (clean under E3)",
                       f"{len(c)} ({int((~c.e3_leaked).sum())})"))
    overlap = pd.DataFrame(counts, columns=["quantity", "count"])
    print(overlap.to_string(index=False))
    q = np.quantile(kag.fig_ncc, [0.05, 0.25, 0.5, 0.75, 0.95])
    print("best figshare NCC quantiles (5, 25, 50, 75, 95%):", np.round(q, 3))
    print("share of Kaggle tumour images by best NCC band:",
          pd.cut(kag.fig_ncc, [-1, 0.9, 0.95, 0.98, 0.99, 1.01]).value_counts(sort=False).to_dict())

    OUT.mkdir(parents=True, exist_ok=True)
    orient.to_csv(OUT / "t21_orientations.csv", index=False)
    kag[["path", "split", "class", "fig_file", "fig_class", "fig_ncc", "fig_mirrored", "traceable", "pid",
         "e3_leaked"]].to_csv(OUT / "t21_figshare_match.csv", index=False, float_format="%.4f")
    overlap.to_csv(OUT / "t21_patient_overlap.csv", index=False)


if __name__ == "__main__":
    main()

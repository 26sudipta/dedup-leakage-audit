"""T25: E3 (brain-MRI natural twins) with the cheap learners, plus the explanation checks.

Run from the project root (after committing the code):
    .venv/bin/python code/scripts/t25_e3_cheap.py            # run, then summarise
    .venv/bin/python code/scripts/t25_e3_cheap.py --summary  # summarise existing runs only

1. Runs 1-NN and the linear probe on e3_brain_mri (twin groups, as in the
   anchor) and e3_brain_mri_patient (also counting a shared figshare patient
   as a leak; added 18 Oct 2026), 10 replicates each.
2. Table II rows: Δtest, I, LB, D, S and Acc(L, f-) with 95% cluster-bootstrap
   intervals (2,000 resamples over test-image groups, crossed with replicates),
   plus the anchor's own check with the full model (Δtest_full).
3. Twin label agreement: for each leaked test image, do all its training twins
   carry its label? And are leaked images with a mismatched twin scored below
   clean ones (the fourth explanation's signature)?
4. Shortcut probes on the official split, trained on the training images and
   scored on the test images (balanced accuracy, chance 0.25):
   - border-only: the E2a yardstick (mean colour of the four border strips);
   - border pixels and centre pixels: a linear probe on a 16 x 16 grayscale
     view of the border (centre blanked) or of the central 60%;
   - file structure: gradient boosting on file features (format, mode, size,
     width, height, bytes per pixel, JPEG quantisation tables, subsampling,
     progressive, EXIF), the anchor's header probe (0.959 tumour vs none,
     0.652 four classes).
Writes results/tables/t25_e3_cheap.csv, t25_twin_labels.csv, t25_probes.csv.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/src"))
from leakage import data, estimands, plant, runner  # noqa: E402

CONFIGS = ["e3_brain_mri", "e3_brain_mri_patient"]
LEARNERS = ["1nn", "linear"]
OUT = ROOT / "results/tables"
VIEW = 16


def load_runs(name, learner):
    """All replicates of one config and learner, checked to share one test set."""
    runs = sorted((runner.results_dir() / "runs").glob(f"{name}_{learner}_s*.json"),
                  key=lambda p: int(p.stem.rsplit("_s", 1)[1]))
    recs = [json.loads(p.read_text()) for p in runs]
    recs = [r for r in recs if not r.get("dry_run_fraction")]
    assert recs, f"no runs for {name} {learner}"
    cfg = json.loads((ROOT / f"code/configs/{name}.json").read_text())
    assert sorted(r["seed"] for r in recs) == sorted(cfg["seeds"]), f"{name} {learner}: replicates missing"
    t0 = recs[0]["test"]
    for r in recs:
        assert r["test"] == t0, "replicates of a natural design must share the test set"
        assert runner.replicate_config(r["config"]) == runner.replicate_config(cfg), \
            f"{r['run_id']} was made with another config"
        assert r["code_hash"] == recs[0]["code_hash"], "replicates come from different code"
    return recs


def summarise(name, learner, n_boot=2000):
    recs = load_runs(name, learner)
    y = np.asarray(recs[0]["test"]["label"])
    leaked = np.asarray(recs[0]["test"]["leaked"])
    groups = np.asarray(recs[0]["test"]["group_id"])
    correct = {m: np.stack([np.asarray(r["pred"][m]) == y for r in recs]).astype(int) for m in ("plus", "minus", "full")}
    lk = np.tile(leaked, (len(recs), 1))
    boot = estimands.cluster_bootstrap(correct["plus"], correct["minus"], lk, groups, n_boot=n_boot, seed=0)
    full = estimands.cluster_bootstrap(correct["full"], correct["full"], lk, groups, n_boot=n_boot, seed=0)
    gap = estimands.identity_gap(estimands.per_replicate(correct["plus"], correct["minus"], lk))
    assert np.abs(gap).max() < 1e-9, "identity fails"
    row = {"config": name, "learner": learner, "replicates": len(recs), "n_test": len(y),
           "n_leaked": int(leaked.sum()), "w": boot.estimate["w"]}
    for k, label in [("delta_test", "delta_test"), ("I", "I"), ("LB", "LB"), ("D", "D"), ("S", "S"),
                     ("acc_L_minus", "acc_L_minus"), ("acc_C_minus", "acc_C_minus"),
                     ("acc_L_plus", "acc_L_plus"), ("acc_C_plus", "acc_C_plus")]:
        lo, hi = boot.interval(k)
        row |= {label: boot.estimate[k], f"{label}_lo": lo, f"{label}_hi": hi}
    lo, hi = full.interval("delta_test")
    row |= {"delta_test_full": full.estimate["delta_test"], "delta_test_full_lo": lo, "delta_test_full_hi": hi,
            "acc_all_full": full.estimate["acc_all_plus"], "n_train": recs[0]["n_train"],
            "plus_shortfall": recs[0]["design_notes"].get("plus_shortfall_by_label"),
            "git_commit": recs[0]["git_commit"], "code_hash": recs[0]["code_hash"]}
    return row, correct, y, leaked, recs[0]["test"]["path"]


def twin_labels(df, correct, y, leaked, test_paths):
    """Label agreement between each leaked test image and its training twins (E3 twin groups)."""
    train, test = df[df.split == "train"], df[df.split == "test"]
    assert list(test.path) == list(test_paths) and (test.label.to_numpy() == y).all(), "test rows out of order"
    by_group = train.groupby("group_id").label.agg(lambda s: set(s))
    rows = []
    for k, (g, lab) in enumerate(zip(test.group_id, test.label)):
        if not leaked[k]:
            continue
        labels = by_group[g]
        rows.append({"path": test.path.iloc[k], "label": int(lab), "twin_labels": sorted(int(x) for x in labels),
                     "agrees": labels == {lab}, "index": k})
    t = pd.DataFrame(rows)
    mism = t["index"][~t.agrees].to_numpy()
    clean = np.flatnonzero(~leaked.astype(bool))
    summary = [("leaked test images", len(t)),
               ("  all training twins share its label", int(t.agrees.sum())),
               ("  some training twin has another label", int((~t.agrees).sum())),
               ("twin label agreement", float(t.agrees.mean()))]
    for m in ("full", "plus", "minus"):
        acc = correct[m].mean(axis=0)
        summary += [(f"{m}: accuracy on leaked images with a mismatched twin",
                     float(acc[mism].mean()) if len(mism) else float("nan")),
                    (f"{m}: accuracy on clean images", float(acc[clean].mean()))]
    return pd.DataFrame(summary, columns=["quantity", "value"]), t


def test_leaked(df):
    train, test = df[df.split == "train"], df[df.split == "test"]
    return test.group_id.isin(set(train.group_id)).to_numpy().astype(int)


def file_features(root, path):
    """What a file says about itself without its pixels being looked at."""
    p = root / path
    with Image.open(p) as im:
        q = getattr(im, "quantization", None) or {}
        info = im.info
        w, h = im.size
        f = {"jpeg": int(im.format == "JPEG"), "png": int(im.format == "PNG"),
             "channels": len(im.getbands()), "width": w, "height": h, "aspect": w / h,
             "bytes": p.stat().st_size, "bytes_per_pixel": p.stat().st_size / (w * h),
             "n_qtables": len(q), "q0_sum": sum(q.get(0, [])), "q1_sum": sum(q.get(1, [])),
             "q0_first": (q.get(0) or [0])[0], "progressive": int(bool(info.get("progressive") or info.get("progression"))),
             "exif": int("exif" in info), "icc": int("icc_profile" in info), "jfif": int("jfif" in info),
             "dpi": float((info.get("dpi") or (0, 0))[0])}
        if im.format == "JPEG":
            from PIL import JpegImagePlugin
            f["subsampling"] = JpegImagePlugin.get_sampling(im)
        else:
            f["subsampling"] = -2
    return f


def view_vectors(images, which):
    """16 x 16 grayscale view: the border with the centre blanked to the border's mean, or the centre crop."""
    out = []
    for im in images:
        g = np.asarray(im.convert("L"), np.float32)
        m = plant.border_mask(*g.shape)
        if which == "border":
            g = g.copy()
            g[~m] = g[m].mean()
        else:
            rows, cols = np.nonzero(~m)
            g = g[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
        out.append(np.asarray(Image.fromarray(g.astype(np.uint8)).resize((VIEW, VIEW), Image.BILINEAR),
                              np.float32).ravel() / 255.0)
    return np.stack(out)


def probes(df, leaked):
    train, test = df[df.split == "train"], df[df.split == "test"]
    ytr, yte = train.label.to_numpy(), test.label.to_numpy()
    clean = ~leaked.astype(bool)
    root = data.resolve_root()
    tr_im = [data.read_image(p) for p in train.path]
    te_im = [data.read_image(p) for p in test.path]
    rows = []

    def score(name, pred, chance=0.25, y=yte):
        rows.append({"probe": name, "balanced_accuracy": balanced_accuracy_score(y, pred),
                     "balanced_accuracy_clean": balanced_accuracy_score(y[clean], pred[clean]), "chance": chance})

    bp = plant.BorderProbe(tr_im, ytr, te_im, yte)
    rows.append({"probe": "border-only (strip mean colours, E2a yardstick)", "balanced_accuracy": bp.accuracy(0.0),
                 "balanced_accuracy_clean": np.nan, "chance": 0.25})
    for which in ("border", "centre"):
        xtr, xte = view_vectors(tr_im, which), view_vectors(te_im, which)
        sc = StandardScaler().fit(xtr)
        probe = plant.fit_probe(sc.transform(xtr), ytr)
        score(f"{which} pixels (16x16 grayscale, linear probe)", probe.predict(sc.transform(xte)))
    ftr = pd.DataFrame([file_features(root, p) for p in train.path])
    fte = pd.DataFrame([file_features(root, p) for p in test.path])[ftr.columns]
    for task, (a, b, chance) in {"four classes": (ytr, yte, 0.25),
                                 "tumour vs none": ((ytr == 2).astype(int), (yte == 2).astype(int), 0.5)}.items():
        gb = HistGradientBoostingClassifier(random_state=0, class_weight="balanced").fit(ftr, a)
        score(f"file structure, {task} (gradient boosting)", gb.predict(fte), chance, b)
    return pd.DataFrame(rows), ftr.assign(label=ytr, split="train"), fte.assign(label=yte, split="test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true", help="summarise existing runs only")
    args = ap.parse_args()
    assert data.BRAIN_CLASSES[2] == "notumor"
    if not args.summary:
        for name in CONFIGS:
            cfg = json.loads((ROOT / f"code/configs/{name}.json").read_text())
            for path in runner.run(cfg, only_learners=LEARNERS):
                e = json.loads(path.read_text())["estimands"]
                print(f"{path.stem}: w={e['w']:.3f} Δtest={e['delta_test']:+.4f} I={e['I']:+.4f} LB={e['LB']:+.4f} "
                      f"D={e['D']:+.4f} S={e['S']:+.4f} Δtest_full={e['delta_test_full']:+.4f}")
    rows, keep = [], {}
    for name in CONFIGS:
        for learner in LEARNERS:
            row, correct, y, leaked, paths = summarise(name, learner)
            rows.append(row)
            keep[name, learner] = correct, y, leaked, paths
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "t25_e3_cheap.csv", index=False, float_format="%.5f")
    cols = ["config", "learner", "n_leaked", "delta_test", "I", "LB", "D", "S", "acc_L_minus", "delta_test_full"]
    print(table[cols].to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

    df = runner.load_table(json.loads((ROOT / "code/configs/e3_brain_mri.json").read_text()))
    tl = []
    for learner in LEARNERS:
        correct, y, leaked, paths = keep["e3_brain_mri", learner]
        assert (leaked == test_leaked(df)).all(), "the runs' leaked mask is not E3's twin-group mask"
        s, per_image = twin_labels(df, correct, y, leaked, paths)
        tl.append(s.assign(learner=learner))
    tl = pd.concat(tl)
    tl.to_csv(OUT / "t25_twin_labels.csv", index=False)
    per_image[~per_image.agrees].drop(columns="index").to_csv(OUT / "t25_twin_label_mismatches.csv", index=False)
    print(tl.to_string(index=False))

    # Exploratory: D within each class. Leaked and clean images differ in class mix (E3 leaks 394
    # of the 400 tumour-free test images), so the overall D partly measures which classes leaked.
    pc = []
    for (name, learner), (correct, y, leaked, _) in keep.items():
        lk = leaked.astype(bool)
        for c, cls in enumerate(data.BRAIN_CLASSES):
            k = y == c
            acc = {m: correct[m].mean(axis=0) for m in ("plus", "minus")}
            pc.append({"config": name, "learner": learner, "class": cls, "n_leaked": int((k & lk).sum()),
                       "n_clean": int((k & ~lk).sum()),
                       "acc_L_minus": acc["minus"][k & lk].mean() if (k & lk).any() else np.nan,
                       "acc_C_minus": acc["minus"][k & ~lk].mean() if (k & ~lk).any() else np.nan,
                       "acc_L_plus": acc["plus"][k & lk].mean() if (k & lk).any() else np.nan})
    pc = pd.DataFrame(pc)
    pc["D_within_class"] = pc.acc_L_minus - pc.acc_C_minus
    pc.to_csv(OUT / "t25_per_class.csv", index=False, float_format="%.4f")
    print(pc.to_string(index=False))

    pr, ftr, fte = probes(df, keep["e3_brain_mri", "1nn"][2])
    pr.to_csv(OUT / "t25_probes.csv", index=False, float_format="%.4f")
    print(pr.to_string(index=False))
    write_table2_draft()


def write_table2_draft():
    """paper/sections/table2_draft.md from the saved T25 tables: the cheap-learner rows of Table II.

    The fine-tuned rows come from T32 in Phase 6.
    """
    import ast

    table = pd.read_csv(OUT / "t25_e3_cheap.csv")
    table["n_train"] = table.n_train.map(ast.literal_eval)
    tl, pr = pd.read_csv(OUT / "t25_twin_labels.csv"), pd.read_csv(OUT / "t25_probes.csv")
    pc = pd.read_csv(OUT / "t25_per_class.csv")
    def ci(r, k):
        return f"{100 * r[k]:+.1f} [{100 * r[k + '_lo']:+.1f}, {100 * r[k + '_hi']:+.1f}]"
    names = {"1nn": "1-NN", "linear": "Linear probe"}
    lines = ["# Table II draft (brain-MRI case study)", "",
             "Generated by `code/scripts/t25_e3_cheap.py` from the T25 runs; points of accuracy, mean of 10 replicates,",
             "95% cluster-bootstrap intervals. FT-std and FT-mem rows come from T32 (Phase 6). Draft, not for the paper as is.", ""]
    for name, title in [("e3_brain_mri", "E3, twin groups (as in the anchor)"),
                        ("e3_brain_mri_patient", "E3, a shared figshare patient also counts as leaked (extra row)")]:
        lines += [f"## {title}", "", "| Learner | Δtest (full model) | Δtest | I | LB | D | S | Acc(L, f−) |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for _, r in table[table.config == name].iterrows():
            lines.append(f"| {names[r.learner]} | {ci(r, 'delta_test_full')} | {ci(r, 'delta_test')} | {ci(r, 'I')} | "
                         f"{ci(r, 'LB')} | {ci(r, 'D')} | {ci(r, 'S')} | {ci(r, 'acc_L_minus')} |")
        if name == "e3_brain_mri":
            lines += ["| FT-std | (T32) | | | | | | |", "| FT-mem | (T32) | | | | | | |"]
        r0 = table[table.config == name].iloc[0]
        lines += ["", f"{r0.n_leaked} of {r0.n_test} test images leaked (w = {r0.w:.3f}); f+ and f− train on "
                  f"{r0.n_train['plus']} images each, the full model on {r0.n_train['full']}."]
        pcs = pc[(pc.config == name) & (pc.learner == "linear")]
        lines += ["Clean test images by class: " + ", ".join(f"{r['class']} {r.n_clean}" for _, r in pcs.iterrows())
                  + ". Linear probe D within each class: "
                  + ", ".join(f"{r['class']} {100 * r.D_within_class:+.1f}" for _, r in pcs.iterrows()
                              if r.n_clean >= 20) + " (classes with at least 20 clean images).", ""]
        if name == "e3_brain_mri_patient":
            lines += ["Cheap learners only (decided 18 Oct 2026). Caution: almost every figshare patient is on both sides, "
                      "so the clean images left are mostly tumour images with no figshare source, and f+ and f− keep "
                      "few tumour images; part of this row's gaps is that shift in source, not leakage alone.", ""]
    agree = tl[(tl.learner == "1nn") & (tl.quantity.str.strip() == "twin label agreement")].value.iloc[0]
    n_mis = int(tl[(tl.learner == "1nn") & (tl.quantity.str.strip() == "some training twin has another label")].value.iloc[0])
    border = pr[pr.probe.str.startswith("border-only")].balanced_accuracy.iloc[0]
    fs4 = pr[pr.probe.str.contains("four classes")].balanced_accuracy.iloc[0]
    fs2 = pr[pr.probe.str.contains("tumour vs none")].balanced_accuracy.iloc[0]
    lines += ["## Footer", "",
              "- Twin rate: 479 of 1,600 test images at NCC 0.98 (1,083 with mirror images; T18, T21).",
              f"- Twin label agreement: {agree:.3f} ({n_mis} leaked test images have a training twin with another label).",
              f"- Border-only balanced accuracy: {border:.3f} (chance 0.25). File-structure probe: {fs4:.3f} four classes, "
              f"{fs2:.3f} tumour vs none (anchor: 0.652 and 0.959).", "",
              "## Verdict row (cheap learners only so far)", "",
              "To be filled from the registered signatures once the FT rows exist.", ""]
    out = ROOT / "paper/sections/table2_draft.md"
    out.write_text("\n".join(lines))
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    if os.environ.get("LEAKAGE_ALLOW_DIRTY") == "1" and "--summary" not in sys.argv:
        print("note: LEAKAGE_ALLOW_DIRTY=1, so these runs are not tied to a commit")
    main()

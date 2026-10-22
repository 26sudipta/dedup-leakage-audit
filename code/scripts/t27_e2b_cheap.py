"""T27: E2b (PlantVillage colour vs segmented, leaf groups) with the cheap learners.

Run from the project root (after committing the code; the learners need T22's stores):
    .venv/bin/python code/scripts/t27_e2b_cheap.py              # probe, run, summarise
    .venv/bin/python code/scripts/t27_e2b_cheap.py --probe-only # border probe only (no T22 stores needed)
    .venv/bin/python code/scripts/t27_e2b_cheap.py --summary    # probe and summarise existing runs

1. Border-only probe on both variants, on each replicate's leaf-disjoint
   split (train leaves vs test leaves): does segmentation remove the
   background cue? Same yardstick as E2a (mean colour of the four border
   strips, logistic regression, balanced accuracy; chance 1/31). The leaf
   reaches into the border strips, so a background-only probe on the colour
   photos (the pixels segmentation blacks out) is added.
2. Runs 1-NN and the linear probe on e2b_plantvillage_color and
   e2b_plantvillage_segmented, 10 replicates each. Both variants have the
   same rows, leaves and seeds, so replicate r splits and plants the same
   leaves in both (checked below).
3. Estimands with 95% intervals from the leaf bootstrap for replicates with
   their own test sets (estimands.cluster_bootstrap_ragged), and the RQ2
   contrast LB(segmented) - LB(colour), paired by replicate and resampled jointly.
Writes results/tables/t27_border_probe.csv and t27_e2b_cheap.csv.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/src"))
from leakage import data, estimands, plant, runner  # noqa: E402

CONFIGS = {"color": "e2b_plantvillage_color", "segmented": "e2b_plantvillage_segmented"}
LEARNERS = ["1nn", "linear"]
OUT = ROOT / "results/tables"


def config(name):
    return json.loads((ROOT / f"code/configs/{name}.json").read_text())


def border_probe():
    """Border-only balanced accuracy per variant and replicate, on the replicate's leaf split."""
    rows, splits = [], {}
    for variant, name in CONFIGS.items():
        cfg = config(name)
        df = runner.load_table(cfg)
        print(f"{variant}: border views of {len(df)} images", flush=True)
        views = np.stack([plant.border_view(data.read_image(p)) for p in df.path])
        pos = pd.Series(np.arange(len(df)), index=df.index)
        for seed in cfg["seeds"]:
            d = runner.design_planted_group(df, cfg, seed)
            splits[variant, seed] = (d["train"].group_id.tolist(), d["test"].group_id.tolist())
            xtr, xte = views[pos[d["train"].index]], views[pos[d["test"].index]]
            sc = StandardScaler().fit(xtr)
            probe = plant.fit_probe(sc.transform(xtr), d["train"].label.to_numpy(), seed)
            acc = balanced_accuracy_score(d["test"].label, probe.predict(sc.transform(xte)))
            rows.append({"variant": variant, "seed": seed, "n_train": len(d["train"]), "n_test": len(d["test"]),
                         "border_only_balanced_accuracy": acc, "chance": 1 / df.label.nunique()})
    for seed in config(CONFIGS["color"])["seeds"]:  # the pairing the contrast relies on
        assert splits["color", seed] == splits["segmented", seed], f"replicate {seed} splits the variants differently"
    return pd.DataFrame(rows)


def background_view(colour, segmented, dark=30):
    """Mean and spread of the colour photo's background, found as the pixels the segmented copy blacked out.

    7 numbers: mean R, G, B and their standard deviations over the background,
    and the background's share of the image. Segmentation sets the background
    to (near) black, so on segmented images this view carries no information
    by construction; on colour photos it is exactly the cue segmentation removes.
    """
    c = np.asarray(colour.convert("RGB"), np.float32) / 255.0
    s = np.asarray(segmented.convert("RGB").resize(colour.size), np.float32)
    bg = s.sum(axis=2) < dark
    if bg.sum() < 10:  # nearly no background: fall back to the whole image's border strip
        bg = plant.border_mask(*bg.shape)
    px = c[bg]
    return np.concatenate([px.mean(axis=0), px.std(axis=0), [bg.mean()]])


def background_probe():
    """Background-only balanced accuracy of the colour photos, on each replicate's leaf split.

    Added 18 Oct 2026: in PlantVillage the leaf reaches into the border strips,
    so the border-only view still sees leaf pixels on segmented images; this
    view looks at the background alone. The background's share of the image
    is the leaf's size seen from outside, so it is also probed on its own, and
    the background's colour without it.
    """
    cfg = config(CONFIGS["color"])
    col, seg = runner.load_table(cfg), runner.load_table(config(CONFIGS["segmented"]))
    assert (col.group_id.to_numpy() == seg.group_id.to_numpy()).all() and (col.label.to_numpy() == seg.label.to_numpy()).all()
    cache = data.resolve_root() / "interim/t27_background_views.npz"
    key = hashlib.sha1("\n".join(col.path + "|" + seg.path).encode()).hexdigest()
    if cache.exists() and str(np.load(cache)["key"]) == key:
        views = np.load(cache)["views"]
    else:
        print(f"background views of {len(col)} photos", flush=True)
        views = np.stack([background_view(data.read_image(a), data.read_image(b)) for a, b in zip(col.path, seg.path)])
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, views=views, key=key)
    assert views.shape == (len(col), 7) and np.isfinite(views).all()
    pos = pd.Series(np.arange(len(col)), index=col.index)
    feature_sets = {"color, background only": slice(0, 7), "color, background colour only": slice(0, 6),
                    "color, background share only": slice(6, 7)}
    rows = []
    for seed in cfg["seeds"]:
        d = runner.design_planted_group(col, cfg, seed)
        for variant, cols in feature_sets.items():
            xtr, xte = views[pos[d["train"].index], cols], views[pos[d["test"].index], cols]
            sc = StandardScaler().fit(xtr)
            probe = plant.fit_probe(sc.transform(xtr), d["train"].label.to_numpy(), seed)
            rows.append({"variant": variant, "seed": seed, "n_train": len(d["train"]), "n_test": len(d["test"]),
                         "border_only_balanced_accuracy": balanced_accuracy_score(d["test"].label,
                                                                                  probe.predict(sc.transform(xte))),
                         "chance": 1 / col.label.nunique(), "background_share_mean": float(views[:, 6].mean())})
    return pd.DataFrame(rows)


def load_reps(name, learner):
    cfg = config(name)
    recs = []
    for seed in cfg["seeds"]:
        p = runner.results_dir() / "runs" / f"{name}_{learner}_s{seed}.json"
        r = json.loads(p.read_text())
        assert runner.replicate_config(r["config"]) == runner.replicate_config(cfg) and not r.get("dry_run_fraction"), \
            f"{p.name} is not a full run of this config"
        recs.append(r)
    assert len({r["code_hash"] for r in recs}) == 1, "replicates come from different code"
    out = []
    for r in recs:
        y = np.asarray(r["test"]["label"])
        out.append(((np.asarray(r["pred"]["plus"]) == y).astype(int), (np.asarray(r["pred"]["minus"]) == y).astype(int),
                    np.asarray(r["test"]["leaked"]), np.asarray(r["test"]["group_id"])))
    return recs, out


def summarise(n_boot=2000):
    rows, boots = [], {}
    for variant, name in CONFIGS.items():
        for learner in LEARNERS:
            recs, reps = load_reps(name, learner)
            b = estimands.cluster_bootstrap_ragged(reps, n_boot=n_boot, seed=0)
            for (p, m, l, _) in reps:
                gap = estimands.identity_gap(estimands.per_replicate(p, m, l))
                assert abs(gap[0, 0]) < 1e-9, "identity fails"
            boots[variant, learner] = (b, reps)
            row = {"variant": variant, "learner": learner, "replicates": len(reps),
                   "n_test_mean": float(np.mean([len(r[0]) for r in reps])), "git_commit": recs[0]["git_commit"]}
            for k in ("w", "delta_test", "I", "LB", "D", "S", "acc_L_minus", "acc_C_minus", "acc_L_plus"):
                lo, hi = b.interval(k)
                row |= {k: b.estimate[k], f"{k}_lo": lo, f"{k}_hi": hi}
            rows.append(row)
    for learner in LEARNERS:  # RQ2: LB(segmented) - LB(colour), same replicates and same resamples
        (bs, rs), (bc, rc) = boots["segmented", learner], boots["color", learner]
        for (_, _, ls, gs), (_, _, lc, gc) in zip(rs, rc):
            assert (gs == gc).all() and (ls == lc).all(), "colour and segmented replicates are not paired"
        diff = bs.draws["LB"] - bc.draws["LB"]
        lo, hi = np.nanpercentile(diff, [2.5, 97.5])
        rows.append({"variant": "segmented - color", "learner": learner, "replicates": len(rs),
                     "LB": bs.estimate["LB"] - bc.estimate["LB"], "LB_lo": lo, "LB_hi": hi})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-only", action="store_true")
    ap.add_argument("--summary", action="store_true", help="summarise existing runs (no new runs)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    probe = pd.concat([border_probe(), background_probe()], ignore_index=True)
    probe.to_csv(OUT / "t27_border_probe.csv", index=False, float_format="%.4f")
    print(probe.groupby("variant").border_only_balanced_accuracy.agg(["mean", "min", "max"]).to_string())
    if args.probe_only:
        return
    if not args.summary:
        for name in CONFIGS.values():
            for path in runner.run(config(name), only_learners=LEARNERS):
                e = json.loads(path.read_text())["estimands"]
                print(f"{path.stem}: w={e['w']:.3f} Δtest={e['delta_test']:+.4f} I={e['I']:+.4f} "
                      f"LB={e['LB']:+.4f} D={e['D']:+.4f} S={e['S']:+.4f}")
    table = summarise()
    table.to_csv(OUT / "t27_e2b_cheap.csv", index=False, float_format="%.5f")
    cols = ["variant", "learner", "w", "delta_test", "I", "LB", "LB_lo", "LB_hi", "D", "S", "acc_L_minus"]
    print(table[[c for c in cols if c in table]].to_string(index=False, float_format=lambda v: f"{v:+.4f}"))


if __name__ == "__main__":
    main()

"""T23: E1 (planted copies on CIFAR-10 and brain MRI, and CIFAR-10's natural duplicates) with the cheap learners.

Run from the project root (after committing the code; the planted configs need T22's stores in
data/interim/embeddings/):
    .venv/bin/python code/scripts/t23_e1_cheap.py            # run, then summarise
    .venv/bin/python code/scripts/t23_e1_cheap.py --summary  # summarise existing runs only

Runs 1-NN and the linear probe on the six planted E1 configs (easy, random and hard leaks, 10
replicates each; every replicate plants its own leaks) and on e1_cifar10_natural (CIFAR-10's own
duplicates, a natural design like E3). For each config and learner: the estimands with 95%
cluster-bootstrap intervals (2,000 resamples over test-image groups, crossed with replicates; the
test set is shared within a config, the leaked set differs by replicate). Every run is checked:
the identity holds, the stored estimands match a recomputation from the predictions, and the
replicates share one config, one test set and one version of the code.
Writes results/tables/t23_e1_cheap.csv.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/src"))
from leakage import estimands, runner  # noqa: E402

CONFIGS = ["e1_cifar10_easy", "e1_cifar10_random", "e1_cifar10_hard", "e1_cifar10_natural",
           "e1_brain_mri_easy", "e1_brain_mri_random", "e1_brain_mri_hard"]
LEARNERS = ["1nn", "linear"]
OUT = ROOT / "results/tables"
REPORT = ["w", "delta_test", "I", "LB", "D", "S", "acc_L_plus", "acc_L_minus", "acc_C_plus", "acc_C_minus"]


def config(name):
    return json.loads((ROOT / f"code/configs/{name}.json").read_text())


def load_runs(name, learner):
    """Every replicate of one config and learner, checked to be full runs of this config on one test set."""
    cfg = config(name)
    recs = []
    for seed in cfg["seeds"]:
        p = runner.results_dir() / "runs" / f"{name}_{learner}_s{seed}.json"
        r = json.loads(p.read_text())
        assert runner.replicate_config(r["config"]) == runner.replicate_config(cfg) and not r.get("dry_run_fraction"), \
            f"{p.name} is not a full run of {name}"
        assert {"plus", "minus"} <= set(r["pred"]), f"{p.name} is unfinished"
        recs.append(r)
    t0 = recs[0]["test"]
    for r in recs:
        assert (r["test"]["path"], r["test"]["label"], r["test"]["group_id"]) == \
            (t0["path"], t0["label"], t0["group_id"]), f"{r['run_id']}: another test set"
        assert r["code_hash"] == recs[0]["code_hash"], f"{name} {learner}: replicates come from different code"
    return cfg, recs


def summarise(name, learner, n_boot=2000):
    """One table row: estimates and 95% intervals, with the per-run checks."""
    cfg, recs = load_runs(name, learner)
    y = np.asarray(recs[0]["test"]["label"])
    groups = np.asarray(recs[0]["test"]["group_id"])
    correct = {m: np.stack([np.asarray(r["pred"][m]) == y for r in recs]).astype(int)
               for m in recs[0]["pred"]}
    leaked = np.stack([np.asarray(r["test"]["leaked"]) for r in recs])
    per = estimands.per_replicate(correct["plus"], correct["minus"], leaked)
    assert np.abs(estimands.identity_gap(per)).max() < 1e-9, f"{name} {learner}: identity fails"
    for k, r in enumerate(recs):  # the runner's own numbers agree with a recomputation
        for key in ("w", "delta_test", "I", "LB", "D", "S"):
            assert abs(r["estimands"][key] - per[key][0, k]) < 1e-12, f"{r['run_id']}: {key} differs"
    boot = estimands.cluster_bootstrap(correct["plus"], correct["minus"], leaked, groups, n_boot=n_boot, seed=0)
    row = {"config": name, "learner": learner, "difficulty": cfg.get("difficulty", "natural"),
           "replicates": len(recs), "n_test": len(y), "n_leaked_mean": float(leaked.sum(axis=1).mean()),
           "n_train_plus": recs[0]["n_train"]["plus"], "n_train_minus": recs[0]["n_train"]["minus"],
           "tint_alpha": recs[0]["tint_alpha"], "tint_probe_accuracy": recs[0]["tint_probe_accuracy"]}
    for k in REPORT:
        lo, hi = boot.interval(k)
        row |= {k: boot.estimate[k], f"{k}_lo": lo, f"{k}_hi": hi}
    row["p_LB_above_0"] = boot.p_above("LB")
    if "full" in correct:  # natural designs: the anchor's check with every training image
        # with f+ = f- = the full model, the bootstrap's delta_test is acc(all) - acc(clean) of that model
        full = estimands.cluster_bootstrap(correct["full"], correct["full"], leaked, groups, n_boot=n_boot, seed=0)
        lo, hi = full.interval("delta_test")
        row |= {"delta_test_full": full.estimate["delta_test"], "delta_test_full_lo": lo, "delta_test_full_hi": hi}
    row |= {"git_commit": recs[0]["git_commit"], "code_hash": recs[0]["code_hash"],
            "item_store": (recs[0].get("item_store") or {}).get("file")}
    return row


def run_and_summarise(names, out_name, summary_only=False):
    if not summary_only:
        for name in names:
            for path in runner.run(config(name), only_learners=LEARNERS):
                e = json.loads(path.read_text())["estimands"]
                print(f"{path.stem}: w={e['w']:.3f} Δtest={e['delta_test']:+.4f} I={e['I']:+.4f} "
                      f"LB={e['LB']:+.4f} D={e['D']:+.4f} S={e['S']:+.4f}", flush=True)
    table = pd.DataFrame([summarise(n, l) for n in names for l in LEARNERS])
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / out_name, index=False, float_format="%.5f")
    cols = ["config", "learner", "w", "delta_test", "I", "LB", "LB_lo", "LB_hi", "D", "S", "acc_L_plus", "acc_L_minus"]
    print(table[[c for c in cols if c in table]].to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true", help="summarise existing runs (no new runs)")
    args = ap.parse_args()
    run_and_summarise(CONFIGS, "t23_e1_cheap.csv", args.summary)


if __name__ == "__main__":
    main()

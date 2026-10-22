"""T24: E2a (a class-coloured border tint on CIFAR-10) with the cheap learners.

Run from the project root (after committing the code; needs T22's stores in data/interim/embeddings/):
    .venv/bin/python code/scripts/t24_e2a_cheap.py            # run, then summarise
    .venv/bin/python code/scripts/t24_e2a_cheap.py --summary  # summarise existing runs only

Runs 1-NN and the linear probe on the four tint levels (none, and border-only accuracy 0.6, 0.8 and
0.95; the alphas are fixed in the configs at T22), 10 replicates each, with random 10% leaks, and
saves the leak benefit at each level with the same checks and intervals as T23. The border-only
probe accuracy is re-measured on every run and must sit within 0.02 of its level.
Writes results/tables/t24_e2a_cheap.csv.
"""
import argparse

from t23_e1_cheap import config, run_and_summarise

CONFIGS = ["e2a_cifar10_tintnone", "e2a_cifar10_tint0.6", "e2a_cifar10_tint0.8", "e2a_cifar10_tint0.95"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true", help="summarise existing runs (no new runs)")
    args = ap.parse_args()
    table = run_and_summarise(CONFIGS, "t24_e2a_cheap.csv", args.summary)
    for name in CONFIGS:  # the tint each level was run at
        target = config(name)["tint_target"]
        acc = table[table.config == name].tint_probe_accuracy
        if target is not None:
            assert (abs(acc - target) <= 0.02).all(), f"{name}: border-only accuracy {acc.tolist()}, not {target}"


if __name__ == "__main__":
    main()

"""Summarize the exploratory 20% CIFAR-10 dose check.

Reads the 10 FT-std run JSONs from results/runs/ or results/records/dose20/runs/, verifies the algebraic identity on every run,
computes cluster-bootstrap 95% and 90% CIs (2,000 resamples, seed 0) matching
t36_primary_tests.py, and writes results/tables/dose20_cifar10.csv alongside
the 10% reference cells from results/tables/exhibits_cells.csv.

Usage:
    .venv/bin/python code/scripts/dose20_summary.py
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/src"))
sys.path.insert(0, str(ROOT / "code/scripts"))
import t36_primary_tests as t36  # noqa: E402
from leakage import estimands  # noqa: E402

OUT = ROOT / "results/tables/dose20_cifar10.csv"
CONFIGS = ["e1_cifar10_hard_d20", "e1_cifar10_easy_d20"]
SEEDS = [0, 1, 2, 3, 4]


def load_record(cfg_name, seed):
    candidates = [
        ROOT / "results/runs" / f"{cfg_name}_ft_std_s{seed}.json",
        ROOT / "results/records/dose20/runs" / f"{cfg_name}_ft_std_s{seed}.json",
    ]
    found = next((p for p in candidates if p.exists()), None)
    if found is not None:
        return json.loads(found.read_text())
    raw = subprocess.check_output(
        ["git", "show", f"origin/revision/cifar10_dose20:runs/{cfg_name}_ft_std_s{seed}.json"]
    )
    return json.loads(raw)


def main():
    rows = []
    for cfg in CONFIGS:
        reps = []
        max_gap = 0.0
        for s in SEEDS:
            rec = load_record(cfg, s)
            y = np.asarray(rec["test"]["label"])
            plus = (np.asarray(rec["pred"]["plus"]) == y).astype(float)
            minus = (np.asarray(rec["pred"]["minus"]) == y).astype(float)
            leaked = np.asarray(rec["test"]["leaked"], float)
            groups = np.asarray(rec["test"]["group_id"])
            pt_rec = estimands.point_estimates(plus, minus, leaked)
            gap = abs(pt_rec["delta_test"] - (pt_rec["I"] + pt_rec["w"] * pt_rec["D"] - pt_rec["S"]))
            max_gap = max(max_gap, gap)
            assert gap < 1e-12, f"{cfg} s{s}: identity gap {gap}"
            reps.append((plus, minus, leaked, groups))
        (pt, draws), = t36.joint_bootstrap([reps], n_boot=2000, seed=0)
        row = {"config": cfg, "seeds": ",".join(map(str, SEEDS)), "max_identity_gap": max_gap}
        for k in ["w", "delta_test", "I", "LB", "D", "S", "wD", "check_error"]:
            lo95, hi95 = t36.interval(draws[k], 0.95)
            lo90, hi90 = t36.interval(draws[k], 0.90)
            row[k] = pt[k]
            row[f"{k}_lo"] = lo95
            row[f"{k}_hi"] = hi95
            row[f"{k}_lo90"] = lo90
            row[f"{k}_hi90"] = hi90
        rows.append(row)

    # Also append the 10% reference rows for direct side-by-side comparison
    ex = pd.read_csv(ROOT / "results/tables/exhibits_cells.csv").set_index(["config", "learner"])
    for cfg in ["e1_cifar10_hard", "e1_cifar10_easy"]:
        r = ex.loc[(cfg, "ft_std")]
        row = {"config": cfg, "seeds": r["seeds"], "max_identity_gap": np.nan}
        for k in ["w", "delta_test", "I", "LB", "D", "S", "wD", "check_error"]:
            for suf in ("", "_lo", "_hi", "_lo90", "_hi90"):
                row[f"{k}{suf}"] = r[f"{k}{suf}"]
        rows.append(row)

    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, float_format="%.6f")

    for r in df.itertuples():
        print(
            f"{r.config:22s} w={r.w*100:5.2f}%  "
            f"dtest={r.delta_test*100:+6.2f}  I={r.I*100:+6.2f} [{r.I_lo*100:+5.2f},{r.I_hi*100:+5.2f}]  "
            f"LB={r.LB*100:+6.2f}  D={r.D*100:+6.2f}  S={r.S*100:+5.2f}  "
            f"err={r.check_error*100:+6.2f} [{r.check_error_lo*100:+5.2f},{r.check_error_hi*100:+5.2f}]"
        )
    print("Wrote", OUT)


if __name__ == "__main__":
    main()

"""Secondary sensitivity check: score P7 (and the exploratory 1,084-twin check) in balanced accuracy.

Reads the five registered E3 FT-std run records (from results/runs/ or results/records/finetune/runs/) without retraining, and computes delta_test using
both plain accuracy (verifying exact match with results/tables/t36_primary.csv) and
balanced accuracy (mean recall across the four classes).

Usage:
    .venv/bin/python code/scripts/p7_balanced_accuracy.py
"""
import json
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ANCHOR = ROOT / "results/tables/t18_flagged_test.csv"
OUT = ROOT / "results/tables/p7_balanced_accuracy.csv"
ANCHOR_NCC = 0.98
N_BOOT, BOOT_SEED = 2000, 0


def load_e3_records():
    recs = []
    for s in range(5):
        candidates = [
            ROOT / "results/runs" / f"e3_brain_mri_ft_std_s{s}.json",
            ROOT / "results/records/finetune/runs" / f"e3_brain_mri_ft_std_s{s}.json",
        ]
        found = next((p for p in candidates if p.exists()), None)
        if found is not None:
            recs.append(json.loads(found.read_text()))
        else:
            raw = subprocess.check_output(
                ["git", "show", f"origin/phase6/brain_plantvillage:runs/e3_brain_mri_ft_std_s{s}.json"]
            )
            recs.append(json.loads(raw))
    return recs


def calc_delta_plain(correct, leaked, weights):
    acc_all = (weights * correct).sum(axis=1) / weights.sum(axis=1)
    acc_clean = (weights * correct * (1 - leaked)).sum(axis=1) / (weights * (1 - leaked)).sum(axis=1)
    return acc_all - acc_clean


def calc_delta_bal(correct, y, leaked, weights, classes):
    rec_all, rec_clean = [], []
    for c in classes:
        mc = (y == c).astype(float)
        w_all_c = (weights * mc).sum(axis=1)
        w_cln_c = (weights * mc * (1 - leaked)).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            rec_all.append(np.where(w_all_c > 0, (weights * mc * correct).sum(axis=1) / w_all_c, np.nan))
            rec_clean.append(np.where(w_cln_c > 0, (weights * mc * correct * (1 - leaked)).sum(axis=1) / w_cln_c, np.nan))
    return np.mean(rec_all, axis=0) - np.mean(rec_clean, axis=0)


def bootstrap_delta(recs, leaked_fn, classes, metric="plain", n_boot=N_BOOT, seed=BOOT_SEED, block=200):
    reps, groups = [], []
    for rec in recs:
        y = np.asarray(rec["test"]["label"])
        full = (np.asarray(rec["pred"]["full"]) == y).astype(float)
        lk = leaked_fn(rec).astype(float)
        reps.append((full, y, lk))
        groups.append(np.asarray(rec["test"]["group_id"]))
    universe, inverse = np.unique(np.concatenate(groups), return_inverse=True)
    cuts = np.cumsum([0] + [len(g) for g in groups])
    cluster = [inverse[a:b] for a, b in zip(cuts[:-1], cuts[1:])]
    n_clusters, n_reps = len(universe), len(reps)
    rng = np.random.default_rng(seed)
    draws = []
    for s in range(0, n_boot, block):
        b = min(block, n_boot - s)
        counts = np.stack([np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters)
                           for _ in range(b)]).astype(np.float64)
        picks = rng.integers(0, n_reps, (b, n_reps))
        per = []
        for (full, y, lk), cidx in zip(reps, cluster):
            w = counts[:, cidx]
            d = calc_delta_plain(full, lk, w) if metric == "plain" else calc_delta_bal(full, y, lk, w, classes)
            per.append(d[:, None])
        est = np.concatenate(per, axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            draws.append(np.nanmean(np.take_along_axis(est, picks, axis=1), axis=1))
    draws = np.concatenate(draws)
    pts = [
        (calc_delta_plain(f, lk, np.ones((1, len(f)))) if metric == "plain"
         else calc_delta_bal(f, y, lk, np.ones((1, len(f))), classes))[0]
        for f, y, lk in reps
    ]
    valid = draws[~np.isnan(draws)]
    lo95, hi95 = np.percentile(valid, [2.5, 97.5])
    lo90, hi90 = np.percentile(valid, [5.0, 95.0])

    def p_tail(side, val):
        wrong = np.sum(valid >= val) if side == "below" else np.sum(valid <= val)
        return float((1 + wrong) / (1 + len(valid)))

    return {
        "estimate": float(np.mean(pts)),
        "lo95": float(lo95),
        "hi95": float(hi95),
        "lo90": float(lo90),
        "hi90": float(hi90),
        "p_tost_2": max(p_tail("above", -0.02), p_tail("below", 0.02)),
        "p_tost_1": max(p_tail("above", -0.01), p_tail("below", 0.01)),
        "p_tost_0.5": max(p_tail("above", -0.005), p_tail("below", 0.005)),
        "nan_draws": int(np.isnan(draws).sum()),
    }


def main():
    t = pd.read_csv(ANCHOR).set_index("test_path")
    flagged = t.ncc_lanczos >= ANCHOR_NCC
    assert flagged.sum() == 460
    recs = load_e3_records()
    classes = np.unique(np.asarray(recs[0]["test"]["label"]))
    anc_fn = lambda r: np.array([bool(flagged[p]) for p in r["test"]["path"]])
    e3_fn = lambda r: np.asarray(r["test"]["leaked"], bool)

    rows = []
    for label, fn in [("anchor_460", anc_fn), ("e3_1084_exploratory", e3_fn)]:
        for metric in ("plain", "balanced"):
            res = bootstrap_delta(recs, fn, classes, metric=metric)
            rows.append({"leaked_set": label, "metric": metric, **res})
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, float_format="%.5f")
    shown = df.assign(**{c: df[c] * 100 for c in ["estimate", "lo95", "hi95", "lo90", "hi90"]})
    print(shown.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print("Wrote", OUT)


if __name__ == "__main__":
    main()

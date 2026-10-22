"""T36: the seven registered primary tests (P1-P7), exactly as the OSF registration describes them.

From the project root, after Phase 6:
    python code/scripts/t36_primary_tests.py [DIR ...]          # Phase 6 results folders (default: results/)
    python code/scripts/t36_primary_tests.py --stand-in 1nn DIR  # rehearsal on the cheap learners' records

Each test uses only Phase 6 records that pass phase6.record_problems (registered config and design, this
code, a T4) and exactly the registered seeds; a test whose cells miss a seed is reported as not run and
enters the Holm family with p = 1. --stand-in runs the same analysis on another learner's records with
whatever seeds exist and no record checks, to rehearse the code; its table is not a registered result.

Statistics (estimands.py's conventions): estimates are means over seeds of per-seed values; intervals
come from a cluster bootstrap over test-image groups crossed with seeds, 2,000 resamples, generator
seed 0. Cells compared within a test share their seeds and test groups, so one set of draws serves all
of them (joint_bootstrap) and contrasts are taken within each resample. One-sided p-values are
(1 + draws on the wrong side of 0) / (1 + valid draws). P7 is TOST at +-2 points on the full-data
model's check, with the anchor's leaked set (Lanczos NCC >= 0.98 to a training image, 460 test
images, results/tables/t18_flagged_test.csv). Holm across all seven at a family-wise 0.05.
P7 reads "equivalent" if its Holm-adjusted p < 0.05, "not replicated" if its 95% interval lies
wholly outside +-2 points, and "inconclusive" otherwise.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/src"))
sys.path.insert(0, str(ROOT / "code/scripts"))
import phase6  # noqa: E402
from leakage import estimands, runner  # noqa: E402

N_BOOT, BOOT_SEED, ALPHA = 2000, 0, 0.05
P7_MARGIN, SENSITIVITY = 0.02, (0.01, 0.005)
ANCHOR = ROOT / "results/tables/t18_flagged_test.csv"
ANCHOR_NCC = 0.98
TESTS = [  # (test, cells, estimand, kind): kind "below"/"above" 0, "contrast" (first minus second) above 0, "tost"
    ("P1", ["e1_cifar10_hard"], "check_error", "below"),
    ("P2", ["e1_cifar10_easy"], "check_error", "above"),
    ("P3", ["e1_brain_mri_hard"], "check_error", "below"),
    ("P4", ["e1_brain_mri_easy"], "check_error", "above"),
    ("P5", ["e1_cifar10_random", "e2a_cifar10_tint0.95"], "LB", "contrast"),
    ("P6", ["e2b_plantvillage_segmented", "e2b_plantvillage_color"], "LB", "contrast"),
    ("P7", ["e3_brain_mri"], "delta_test", "tost"),
]
LEARNER = "ft_std"


def joint_bootstrap(cells, n_boot=N_BOOT, seed=BOOT_SEED, block=200):
    """estimands.cluster_bootstrap_ragged for several cells with the same draws.

    cells: list of cells, each a list of replicates (plus, minus, leaked, groups) as 1-D arrays; the
    cells' replicates are aligned (same seeds, in the same order) and replicate r of every cell has the
    same group ids. Every resample draws each group of the union with replacement and, independently,
    the replicates, as in cluster_bootstrap_ragged; for one cell the draws are exactly its draws.
    Returns, per cell, (point estimates, {name: (n_boot,) draws}).
    """
    n_reps = len(cells[0])
    assert all(len(c) == n_reps for c in cells), "cells need the same replicates"
    for c in cells[1:]:
        for a, b in zip(cells[0], c):
            assert np.array_equal(np.asarray(a[3]), np.asarray(b[3])), "paired cells need the same test groups"
    reps = [[tuple(np.asarray(x, np.float64) for x in r[:3]) for r in c] for c in cells]
    groups = [np.asarray(r[3]) for r in cells[0]]
    universe, inverse = np.unique(np.concatenate(groups), return_inverse=True)
    cuts = np.cumsum([0] + [len(g) for g in groups])
    cluster = [inverse[a:b] for a, b in zip(cuts[:-1], cuts[1:])]
    n_clusters = len(universe)
    rng = np.random.default_rng(seed)
    draws = [{k: [] for k in estimands.NAMES} for _ in cells]
    for s in range(0, n_boot, block):
        b = min(block, n_boot - s)
        counts = np.stack([np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters)
                           for _ in range(b)])
        picks = rng.integers(0, n_reps, (b, n_reps))
        for cell, out in zip(reps, draws):
            per = [estimands.per_replicate(p[None], m[None], l[None], counts[:, c].astype(np.float64))
                   for (p, m, l), c in zip(cell, cluster)]
            for k in estimands.NAMES:
                est = np.concatenate([e[k] for e in per], axis=1)
                with warnings.catch_warnings():  # a resample where every replicate is nan; counted later
                    warnings.simplefilter("ignore", RuntimeWarning)
                    out[k].append(np.nanmean(np.take_along_axis(est, picks, axis=1), axis=1))
    result = []
    for cell, out in zip(reps, draws):
        each = [estimands.point_estimates(p, m, l) for p, m, l in cell]  # also checks the inputs
        point = {k: float(np.mean([e[k] for e in each])) for k in estimands.NAMES}
        result.append((point, {k: np.concatenate(v) for k, v in out.items()}))
    return result


def p_tail(draws, side, value=0.0):
    """One-sided bootstrap p for 'the quantity is below (or above) value', over the valid draws."""
    d = draws[~np.isnan(draws)]
    wrong = np.sum(d >= value) if side == "below" else np.sum(d <= value)
    return float((1 + wrong) / (1 + len(d)))


def p_tost(draws, margin):
    """TOST p-value: the larger of p(above -margin) and p(below +margin)."""
    return max(p_tail(draws, "above", -margin), p_tail(draws, "below", margin))


def interval(draws, level):
    d = draws[~np.isnan(draws)]
    lo, hi = np.percentile(d, [50 * (1 - level), 50 * (1 + level)])
    return float(lo), float(hi)


def anchor_mask(paths):
    """The anchor's leaked set on the E3 test images: best Lanczos NCC to a training image >= 0.98."""
    t = pd.read_csv(ANCHOR).set_index("test_path")
    flagged = t.ncc_lanczos >= ANCHOR_NCC
    assert flagged.sum() == 460, "the anchor flagged 460 brain-MRI test images"
    return np.array([bool(flagged[p]) for p in paths])


def registered_seeds():
    seeds = {}
    for _, name, learner, seed in phase6.work():
        seeds.setdefault((name, learner), []).append(seed)
    return {k: sorted(v) for k, v in seeds.items()}


def load_cell(dirs, name, learner, stand_in):
    """{seed: record} for one cell, or (None, why) if it cannot count."""
    cfg = phase6.config(name)
    expected = json.loads(phase6.DESIGNS.read_text()).get(name, {})
    chash = runner.code_hash()
    if stand_in:
        seeds = cfg["seeds"] if learner in ("1nn", "linear") else cfg["ft_seeds"]
    else:
        seeds = registered_seeds()[(name, LEARNER)]
    out, missing = {}, []
    for seed in seeds:
        rec, _ = phase6.find(dirs, name, learner, seed)
        if rec is None or "estimands" not in rec:
            missing.append(seed)
            continue
        if not stand_in:
            problems = phase6.record_problems(rec, cfg, expected.get(str(seed)), chash)
            if problems:
                raise SystemExit(f"{name} {learner} s{seed} cannot count: {', '.join(problems)}")
        out[seed] = rec
    if missing and not stand_in:
        return None, f"{name}: seeds {missing} missing"
    if not out:
        return None, f"{name}: no records"
    return out, ""


def replicates(recs, test):
    """(plus, minus, leaked, groups) per seed; P7 uses the full model as both models, with the anchor's leaked set."""
    reps = []
    for seed in sorted(recs):
        rec = recs[seed]
        y = np.asarray(rec["test"]["label"])
        groups = np.asarray(rec["test"]["group_id"])
        if test == "P7":
            full = (np.asarray(rec["pred"]["full"]) == y).astype(float)
            reps.append((full, full, anchor_mask(rec["test"]["path"]).astype(float), groups))
        else:
            reps.append(((np.asarray(rec["pred"]["plus"]) == y).astype(float),
                         (np.asarray(rec["pred"]["minus"]) == y).astype(float),
                         np.asarray(rec["test"]["leaked"], float), groups))
    return reps


def run_tests(dirs, learner=LEARNER, stand_in=False, n_boot=N_BOOT):
    rows = []
    for test, cells, name, kind in TESTS:
        loaded = [load_cell(dirs, c, learner, stand_in) for c in cells]
        why = "; ".join(w for _, w in loaded if w)
        row = {"test": test, "cells": " vs ".join(cells), "learner": learner, "estimand": name, "kind": kind}
        if why:
            rows.append(row | {"status": "not run", "note": why, "p": 1.0})
            continue
        common = sorted(set.intersection(*[set(r) for r, _ in loaded]))
        recs = [{s: r[s] for s in common} for r, _ in loaded]
        if len(cells) == 2:  # paired cells must be the same test images, leaked the same way, per seed
            for s in common:
                a, b = recs[0][s]["test"], recs[1][s]["test"]
                assert a["group_id"] == b["group_id"] and a["leaked"] == b["leaked"], f"{test} s{s}: cells not paired"
        res = joint_bootstrap([replicates(r, test) for r in recs], n_boot=n_boot)
        if kind == "contrast":
            point = res[0][0][name] - res[1][0][name]
            draws = res[0][1][name] - res[1][1][name]
        else:
            point, draws = res[0][0][name], res[0][1][name]
        if kind == "tost":
            p = p_tost(draws, P7_MARGIN)
            extra = {f"p_tost_{m * 100:g}": p_tost(draws, m) for m in SENSITIVITY}
        else:
            p = p_tail(draws, "below" if kind == "below" else "above")
            extra = {}
        lo, hi = interval(draws, 0.95)
        lo90, hi90 = interval(draws, 0.90)
        rows.append(row | {"status": "run", "seeds": ",".join(map(str, common)), "estimate": point,
                           "lo95": lo, "hi95": hi, "lo90": lo90, "hi90": hi90, "p": p,
                           "nan_draws": int(np.isnan(draws).sum()), **extra})
    df = pd.DataFrame(rows)
    df["p_holm"] = estimands.holm(df.p.to_numpy())
    df["outcome"] = [outcome(r) for r in df.itertuples()]
    return df


def outcome(r):
    if r.status != "run":
        return "not run"
    if r.kind == "tost":
        if r.p_holm < ALPHA:
            return "equivalent"
        if r.lo95 > P7_MARGIN or r.hi95 < -P7_MARGIN:
            return "not replicated"
        return "inconclusive"
    return "pass" if r.p_holm < ALPHA else "fail"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*", help="results folders holding runs/ (default: the results folder)")
    ap.add_argument("--stand-in", metavar="LEARNER", help="rehearse on another learner's records (not registered)")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--out", help="CSV to write (default: results/tables/t36_primary.csv, or ..._standin_LEARNER.csv)")
    args = ap.parse_args()
    dirs = args.dirs or [runner.results_dir()]
    learner = args.stand_in or LEARNER
    df = run_tests(dirs, learner, stand_in=bool(args.stand_in), n_boot=args.n_boot)
    out = Path(args.out) if args.out else ROOT / "results/tables" / (
        f"t36_primary_standin_{learner}.csv" if args.stand_in else "t36_primary.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, float_format="%.5f")
    shown = df.assign(**{c: df[c] * 100 for c in ["estimate", "lo95", "hi95"] if c in df})
    cols = [c for c in ["test", "status", "seeds", "estimate", "lo95", "hi95", "p", "p_holm", "outcome", "note"] if c in shown]
    print(shown[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if args.stand_in:
        print(f"\nStand-in rehearsal with {learner}: not a registered result.")
    print("Wrote", out)


if __name__ == "__main__":
    main()

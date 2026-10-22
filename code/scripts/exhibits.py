"""Phase 7 (T37-T39): the per-cell numbers behind Fig. 2, Fig. 3 and Table II.

From the project root:
    python code/scripts/exhibits.py [DIR ...]           # results folders holding runs/ (default: results/)
    python code/scripts/exhibits.py --final [DIR ...]   # refuse any fine-tuned cell that misses a registered seed

For every cell the paper shows (E1, E2a, E2b, E3) and every learner (1-NN and the linear probe on their
10 draws; FT-std and FT-mem on the registered Phase 6 seeds), this computes the estimands with 95% and
90% intervals: estimands.cluster_bootstrap_ragged, 2,000 resamples, generator seed 0, the same
bootstrap as the registered tests and the T23-T27 tables (for one shared test set it gives exactly
cluster_bootstrap's draws). Natural cells (E1 natural, E3) also get the full-data model's check, with
the cell's own leaked set and, on E3, with the anchor's 460 images.

Checks before a record counts: cheap learners' records are full runs of the config on one test set, with
the runner's estimands equal to a recomputation; fine-tuned records pass phase6.record_problems (the
registered config, design fingerprint and code, on a T4). The identity holds per seed in every cell.
Fine-tuned cells with missing seeds are kept as "partial" (a preview, never a paper number) unless
--final is given, which stops instead. Cells with no records are left out.
Writes results/tables/exhibits_cells.csv: values are fractions; lo/hi are 95%, lo90/hi90 are 90%.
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

N_BOOT, BOOT_SEED = 2000, 0
OUT = ROOT / "results/tables/exhibits_cells.csv"
ANCHOR = ROOT / "results/tables/t18_flagged_test.csv"
# (cell, learners): every cell a figure or table uses
CELLS = [(c, ["1nn", "linear", "ft_std"]) for c in
         ["e1_cifar10_easy", "e1_cifar10_random", "e1_cifar10_hard", "e1_cifar10_natural",
          "e1_brain_mri_easy", "e1_brain_mri_random", "e1_brain_mri_hard",
          "e2a_cifar10_tint0.8", "e2a_cifar10_tint0.95",
          "e2b_plantvillage_color", "e2b_plantvillage_segmented"]]
CELLS += [(c, ["1nn", "linear"]) for c in ["e2a_cifar10_tintnone", "e2a_cifar10_tint0.6", "e3_brain_mri_patient"]]
CELLS += [("e3_brain_mri", ["1nn", "linear", "ft_std", "ft_mem"])]
REPORT = ["w", "delta_test", "I", "LB", "D", "S", "wD", "check_error",
          "acc_L_plus", "acc_L_minus", "acc_C_plus", "acc_C_minus"]
CHEAP = ("1nn", "linear")


def registered_seeds(name, learner):
    return sorted(s for _, n, l, s in phase6.work() if (n, l) == (name, learner))


def load(dirs, name, learner, final=False):
    """(records in seed order, missing seeds), every record checked; ([], seeds) if there are none."""
    cfg = phase6.config(name)
    if learner in CHEAP:
        seeds = cfg["seeds"]
    else:
        seeds = registered_seeds(name, learner)
        expected = json.loads(phase6.DESIGNS.read_text()).get(name, {})
        chash = runner.code_hash()
    recs, missing = [], []
    for seed in seeds:
        rec, _ = phase6.find(dirs, name, learner, seed)
        if rec is None or not {"plus", "minus"} <= set(rec["pred"]):
            missing.append(seed)
            continue
        if learner in CHEAP:
            assert runner.replicate_config(rec["config"]) == runner.replicate_config(cfg) \
                and not rec.get("dry_run_fraction"), f"{rec['run_id']} is not a full run of {name}"
        else:
            problems = phase6.record_problems(rec, cfg, expected.get(str(seed)), chash)
            assert not problems, f"{name} {learner} s{seed} cannot count: {', '.join(problems)}"
        recs.append(rec)
    if learner in CHEAP and missing and recs:  # the cheap runs are complete; a gap means a mixed-up folder
        raise SystemExit(f"{name} {learner}: draws {missing} missing")
    if missing and recs and final:
        raise SystemExit(f"{name} {learner}: seeds {missing} missing (--final)")
    if name.startswith("e2b_"):  # each seed has its own leaf split
        return recs, missing
    for r in recs[1:]:
        assert (r["test"]["path"], r["test"]["label"], r["test"]["group_id"]) == \
            (recs[0]["test"]["path"], recs[0]["test"]["label"], recs[0]["test"]["group_id"]), \
            f"{r['run_id']}: another test set"
    return recs, missing


def correct(rec, model):
    return (np.asarray(rec["pred"][model]) == np.asarray(rec["test"]["label"])).astype(np.float64)


def replicates(recs, plus="plus", minus="minus", mask=None, keep=None):
    """(plus, minus, leaked, groups) per record. mask(rec) replaces the leaked set; keep(rec) picks test images."""
    out = []
    for r in recs:
        leaked = np.asarray(mask(r) if mask else r["test"]["leaked"], np.float64)
        sel = np.asarray(keep(r), bool) if keep else np.ones(len(leaked), bool)
        out.append((correct(r, plus)[sel], correct(r, minus)[sel], leaked[sel], np.asarray(r["test"]["group_id"])[sel]))
    return out


def boot(reps, n_boot=N_BOOT):
    with warnings.catch_warnings():  # dropped resamples are counted in the table instead
        warnings.simplefilter("ignore")
        return estimands.cluster_bootstrap_ragged(reps, n_boot=n_boot, seed=BOOT_SEED)


def interval(draws, level):
    d = draws[~np.isnan(draws)]
    return tuple(float(v) for v in np.percentile(d, [50 * (1 - level), 50 * (1 + level)]))


def stats(b, names, prefix=""):
    row = {}
    for k in names:
        lo, hi = interval(b.draws[k], 0.95)
        lo90, hi90 = interval(b.draws[k], 0.90)
        row |= {prefix + k: b.estimate[k], f"{prefix}{k}_lo": lo, f"{prefix}{k}_hi": hi,
                f"{prefix}{k}_lo90": lo90, f"{prefix}{k}_hi90": hi90}
    return row


def anchor_mask(rec):
    t = pd.read_csv(ANCHOR).set_index("test_path")
    flagged = t.ncc_lanczos >= 0.98
    assert flagged.sum() == 460, "the anchor flagged 460 brain-MRI test images"
    return np.array([bool(flagged[p]) for p in rec["test"]["path"]])


def summarise(name, learner, recs, missing, n_boot=N_BOOT):
    for r in recs:  # the identity per seed, and the runner's numbers match a recomputation
        per = estimands.per_replicate(correct(r, "plus")[None], correct(r, "minus")[None],
                                      np.asarray(r["test"]["leaked"])[None])
        assert abs(estimands.identity_gap(per)[0, 0]) < 1e-9, f"{r['run_id']}: identity fails"
        for k in ("w", "delta_test", "I", "LB", "D", "S"):
            assert abs(r["estimands"][k] - per[k][0, 0]) < 1e-12, f"{r['run_id']}: {k} differs"
    b = boot(replicates(recs), n_boot)
    cfg = phase6.config(name)
    row = {"config": name, "learner": learner, "status": "partial" if missing else "complete",
           "seeds": ",".join(str(r["seed"]) for r in recs), "missing": ",".join(map(str, missing)),
           "difficulty": cfg.get("difficulty", cfg.get("design")),
           "tint_probe_accuracy": recs[0].get("tint_probe_accuracy"),
           "n_test_mean": float(np.mean([len(r["test"]["label"]) for r in recs])),
           "nan_draws": int(np.isnan(b.draws["LB"]).sum())}
    row |= stats(b, REPORT)
    if "full" in recs[0]["pred"]:  # the anchor's check: f+ = f- = the full-data model
        row |= stats(boot(replicates(recs, "full", "full"), n_boot), ["delta_test"], "full_")
        if name == "e3_brain_mri":
            row |= stats(boot(replicates(recs, "full", "full", mask=anchor_mask), n_boot), ["delta_test"], "anchor_full_")
    row["git_commit"] = recs[0].get("git_commit")
    row["code_hash"] = recs[0].get("code_hash")
    return row


def build(dirs, final=False, n_boot=N_BOOT):
    rows = []
    for name, learners in CELLS:
        for learner in learners:
            recs, missing = load(dirs, name, learner, final)
            if recs:
                rows.append(summarise(name, learner, recs, missing, n_boot))
            else:
                print(f"{name} {learner}: no records yet", flush=True)
    return pd.DataFrame(rows)


def check_against_phase4(df):
    """The cheap learners' estimates and 95% intervals must equal the T23-T27 tables (same bootstrap)."""
    tables = [("t23_e1_cheap.csv", "config"), ("t24_e2a_cheap.csv", "config"), ("t25_e3_cheap.csv", "config")]
    n = 0
    for f, key in tables:
        t = pd.read_csv(ROOT / "results/tables" / f)
        for r in t.itertuples():
            mine = df[(df.config == getattr(r, key)) & (df.learner == r.learner)]
            if mine.empty:
                continue
            for k in ("delta_test", "I", "LB", "D", "S"):
                for suffix in ("", "_lo", "_hi"):
                    a, b = mine.iloc[0][k + suffix], getattr(r, k + suffix)
                    assert abs(a - b) < 1e-5, f"{f} {r.config} {r.learner} {k}{suffix}: {a} vs {b}"
            n += 1
    t = pd.read_csv(ROOT / "results/tables/t27_e2b_cheap.csv")
    for r in t[t.variant.isin(["color", "segmented"])].itertuples():
        mine = df[(df.config == f"e2b_plantvillage_{r.variant}") & (df.learner == r.learner)]
        if not mine.empty:
            for k in ("LB", "LB_lo", "LB_hi", "I", "delta_test"):
                assert abs(mine.iloc[0][k] - getattr(r, k)) < 1e-5, f"t27 {r.variant} {r.learner} {k}"
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*", help="results folders holding runs/ (default: the results folder)")
    ap.add_argument("--final", action="store_true", help="stop if a fine-tuned cell misses a registered seed")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    dirs = args.dirs or [runner.results_dir()]
    df = build(dirs, args.final, args.n_boot)
    if args.n_boot == N_BOOT:
        print(f"cheap learners match the Phase 4 tables in {check_against_phase4(df)} rows")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, float_format="%.6f")
    shown = df[["config", "learner", "status", "w", "delta_test", "I", "LB", "D", "S"]].copy()
    for k in ["w", "delta_test", "I", "LB", "D", "S"]:
        shown[k] *= 100
    print(shown.to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
    if (df.status == "partial").any():
        print("\nPartial fine-tuned cells are a preview only; the paper uses --final.")


if __name__ == "__main__":
    main()

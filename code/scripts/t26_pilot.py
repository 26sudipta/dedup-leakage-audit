"""T26: summarise the pilot fine-tuning runs and size the Phase 6 seed count.

Run after the pilot runs (code/notebooks/T26_pilot.ipynb runs them on a Colab T4):
    python code/scripts/t26_pilot.py
Reads the runs of t26_pilot_cifar10 and t26_pilot_brain_mri (FT-std, paired
seeds 100-102, never reused in Phase 6) from the results folder and writes
results/tables/t26_pilot.csv (one row per run) and t26_seed_count.csv.

Each seed is one replicate: its own planted leaks, and f+ and f- trained with
the same seed. Two ways to size the seed count, both for a 1-point effect,
5% two-sided, 80% power, never fewer than 5 seeds:

1. Seeds only (the test set held fixed): a paired t-test over seeds, using the
   spread of the pilot's per-seed estimates. Also for the equivalence test
   (TOST, margin 1 point, true difference 0), and both again for the spread's
   one-sided 80% upper confidence limit, since 3 seeds give a rough spread.
2. As Phase 6 analyses it (cluster bootstrap over test groups crossed with
   seeds): the variance of an n-seed estimate is about A + B/n, where B is the
   between-seed variance and A the part that more seeds cannot remove, from
   test images whose own expected difference varies. A comes from resampling
   test groups with the seeds held fixed: the variance of one seed's estimate
   is about A + T and that of the mean of R seeds about A + T/R. When A alone
   is too large, no seed count reaches 80% power, and the table says so.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import integrate, stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/src"))
from leakage import estimands, learners, runner  # noqa: E402

CONFIGS = ["t26_pilot_brain_mri", "t26_pilot_cifar10"]
ESTIMANDS = ["I", "LB", "delta_test", "S", "D", "check_error"]  # check_error = delta_test - I (P1-P4)
DELTA, ALPHA, POWER, MIN_SEEDS, CAP = 0.01, 0.05, 0.80, 5, 200


def power_difference(n, sd, delta=DELTA, alpha=ALPHA):
    """Power of a paired two-sided t-test with n pairs when the true mean difference is delta."""
    if sd == 0:
        return 1.0
    df, nc = n - 1, delta / (sd / math.sqrt(n))
    t = stats.t.ppf(1 - alpha / 2, df)
    # scipy's noncentral t returns nan far out in a tail (seen on the T26 pilot, where the spread is
    # small, so the nan made more seeds look necessary); there the normal limit is exact to many decimals
    upper, lower = stats.nct.sf(t, df, nc), stats.nct.cdf(-t, df, nc)
    if math.isnan(upper):
        upper = float(stats.norm.sf(t - nc))
    if math.isnan(lower):
        lower = float(stats.norm.cdf(-t - nc))
    return float(upper + lower)


def power_equivalence(n, sd, margin=DELTA, alpha=ALPHA):
    """Power of TOST (two one-sided t-tests at alpha) with n pairs when the true difference is 0.

    TOST shows equivalence when |mean| < margin - t * s / sqrt(n). Exact: the
    mean is normal with sd sd/sqrt(n), independent of the sample sd s, and
    (n-1) s^2 / sd^2 is chi-square with n-1 degrees of freedom; integrate over it.
    """
    if sd == 0:
        return 1.0
    df, t = n - 1, stats.t.ppf(1 - alpha, n - 1)

    def given(q):  # q = (n-1) s^2 / sd^2
        half = margin - t * sd * math.sqrt(q / df) / math.sqrt(n)
        return max(0.0, 2 * stats.norm.cdf(half / (sd / math.sqrt(n))) - 1) * stats.chi2.pdf(q, df)

    q_max = df * (margin * math.sqrt(n) / (t * sd)) ** 2  # beyond it the margin cannot be met
    return float(integrate.quad(given, 0, q_max, limit=200)[0]) if q_max > 0 else 0.0


def power_bootstrap(n, floor_var, between_var, delta=DELTA, alpha=ALPHA, equivalence=False):
    """Normal-approximation power when an n-seed estimate has variance floor_var + between_var / n."""
    se = math.sqrt(floor_var + between_var / n)
    if se == 0:
        return 1.0
    if equivalence:
        return max(0.0, 2 * stats.norm.cdf(delta / se - stats.norm.ppf(1 - alpha)) - 1)
    z = stats.norm.ppf(1 - alpha / 2)
    return float(stats.norm.cdf(delta / se - z) + stats.norm.cdf(-delta / se - z))


def seeds_needed(power_fn):
    """Smallest n >= MIN_SEEDS with power_fn(n) >= POWER; None if not reached by CAP."""
    for n in range(MIN_SEEDS, CAP + 1):
        if power_fn(n) >= POWER:
            return n
    return None


def variance_parts(plus, minus, leaked, groups, n_boot=2000, seed=0):
    """(A, B, G1, GR) for every estimand: the test-group floor A, the between-seed variance B,
    and the group-bootstrap variances of one seed's estimate (G1) and of the R-seed mean (GR)."""
    plus, minus, leaked = (np.asarray(a, np.float64) for a in (plus, minus, leaked))
    n_reps = plus.shape[0]
    _, cluster = np.unique(np.asarray(groups), return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = np.stack([np.bincount(rng.integers(0, cluster.max() + 1, cluster.max() + 1),
                                   minlength=cluster.max() + 1) for _ in range(n_boot)])
    est = estimands.per_replicate(plus, minus, leaked, counts[:, cluster].astype(np.float64))  # (n_boot, R)
    point = estimands.per_replicate(plus, minus, leaked)
    out = {}
    for k in ESTIMANDS:
        g1 = float(np.nanmean(np.nanvar(est[k], axis=0, ddof=1)))
        gr = float(np.nanvar(np.nanmean(est[k], axis=1), ddof=1))
        t = max(0.0, (g1 - gr) * n_reps / (n_reps - 1))
        out[k] = {"A": max(0.0, gr - t / n_reps), "B": float(np.var(point[k][0], ddof=1)), "G1": g1, "GR": gr}
    return out


def load_runs(name):
    cfg = json.loads((ROOT / f"code/configs/{name}.json").read_text())
    recs = []
    for seed in cfg["ft_seeds"]:
        p = runner.results_dir() / "runs" / f"{name}_ft_std_s{seed}.json"
        rec = json.loads(p.read_text())
        assert (runner.replicate_config(rec["config"]) == runner.replicate_config(cfg)
                and rec["epochs_override"] is None and not rec["dry_run_fraction"]), \
            f"{p.name} is not a full run of {name}"
        assert set(rec["pred"]) == {"plus", "minus"} and "estimands" in rec, f"{p.name} is unfinished"
        recs.append(rec)
    assert len({r["code_hash"] for r in recs}) == 1, f"{name}: the seeds ran on different code"
    assert len({json.dumps(r["test"]["path"]) for r in recs}) == 1, f"{name}: the seeds have different test sets"
    return cfg, recs


def main():
    rows, sizing = [], []
    for name in CONFIGS:
        cfg, recs = load_runs(name)
        r = learners.recipe("ft_std", cfg["dataset"])
        for rec in recs:
            e = rec["estimands"]
            assert abs(e["identity_gap"]) < 1e-9, rec["run_id"]
            rows.append({"config": name, "dataset": cfg["dataset"], "seed": rec["seed"], "w": e["w"],
                         "acc_all_plus": e["acc_all_plus"], "acc_all_minus": e["acc_all_minus"],
                         **{k: e[k] for k in ESTIMANDS},
                         "n_train_plus": rec["n_train"]["plus"], "n_train_minus": rec["n_train"]["minus"],
                         "epochs": r.epochs, "seconds_plus": rec["seconds"]["plus"],
                         "seconds_minus": rec["seconds"]["minus"],
                         # each model's time covers its training and one prediction pass over the test set
                         "seconds_per_epoch": (rec["seconds"]["plus"] + rec["seconds"]["minus"]) / (2 * r.epochs),
                         "git_commit": rec["git_commit"], "code_hash": rec["code_hash"]})

        y = np.asarray(recs[0]["test"]["label"])
        plus = np.stack([np.asarray(x["pred"]["plus"]) == y for x in recs]).astype(int)
        minus = np.stack([np.asarray(x["pred"]["minus"]) == y for x in recs]).astype(int)
        leaked = np.stack([np.asarray(x["test"]["leaked"]) for x in recs])
        parts = variance_parts(plus, minus, leaked, recs[0]["test"]["group_id"])
        for k in ESTIMANDS:
            x = np.array([x["estimands"][k] for x in recs])
            n0 = len(x)
            sd = float(np.std(x, ddof=1))
            sd_up = float(sd * math.sqrt((n0 - 1) / stats.chi2.ppf(0.20, n0 - 1)))
            A, B = parts[k]["A"], parts[k]["B"]
            sizing.append({
                "config": name, "estimand": k, "pilot_seeds": n0, "mean": float(x.mean()), "sd_seeds": sd,
                "sd_seeds_upper80": sd_up,
                "seeds_difference": seeds_needed(lambda n: power_difference(n, sd)),
                "seeds_equivalence": seeds_needed(lambda n: power_equivalence(n, sd)),
                "seeds_difference_upper80": seeds_needed(lambda n: power_difference(n, sd_up)),
                "seeds_equivalence_upper80": seeds_needed(lambda n: power_equivalence(n, sd_up)),
                "sd_one_seed_test_groups": math.sqrt(parts[k]["G1"]), "sd_floor_test_groups": math.sqrt(A),
                "seeds_difference_bootstrap": seeds_needed(lambda n: power_bootstrap(n, A, B)),
                "seeds_equivalence_bootstrap": seeds_needed(lambda n: power_bootstrap(n, A, B, equivalence=True)),
            })

    runs = pd.DataFrame(rows)
    out = ROOT / "results/tables"
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "t26_pilot.csv", index=False, float_format="%.5f")
    print(runs.drop(columns=["git_commit", "code_hash"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    sizing = pd.DataFrame(sizing)
    for c in [c for c in sizing if c.startswith("seeds_")]:
        sizing[c] = sizing[c].astype("Int64")  # whole numbers; empty where no seed count up to CAP is enough
    sizing.to_csv(out / "t26_seed_count.csv", index=False, float_format="%.5f")
    print("\nSeeds needed (empty = not reachable with up to", CAP, "seeds):")
    print(sizing.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    per_epoch = runs.groupby("config").seconds_per_epoch.mean()
    print("\nseconds per epoch (training plus a prediction pass):", per_epoch.round(1).to_dict())


if __name__ == "__main__":
    main()

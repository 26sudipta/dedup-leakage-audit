"""T16: the audit quantities, the identity that ties them, and the statistics.

Notation (full plan, section 6). L is the set of leaked test images, C the
clean ones, w = |L| / N. f+ trains with the leak, f- without, on the same
amount of data. Acc(L, f+) is the accuracy of f+ on L. All values are
fractions; multiply by 100 for points.

    Δtest = Acc(all, f+) - Acc(C, f+)      the usual check
    LB    = Acc(L, f+)   - Acc(L, f-)      leak benefit
    S     = Acc(C, f+)   - Acc(C, f-)      spillover
    D     = Acc(L, f-)   - Acc(C, f-)      difficulty gap
    I     = Acc(all, f+) - Acc(all, f-)    causal inflation
    G     = Acc(random split) - Acc(group-disjoint split), each retrained

    Identity:  Δtest = I + w·D - S,   I = w·LB + (1 - w)·S
    So the check's error, Δtest - I, equals w·D - S.

A run is a set of replicates (seeds or draws). Each replicate r has 0/1
correctness arrays for f+ and f- over the same N test images and its own
leaked mask (a draw may leak different images). Point estimates are means
over replicates of the per-replicate estimands.

Intervals: cluster bootstrap over test-image groups (twin clusters, leaves or
patients), crossed with replicates: each resample redraws the groups with
replacement (an image counts as many times as its group was drawn) and,
independently, the replicates. 2,000 resamples; 95% percentile intervals.
Equivalence: the 90% interval inside ±margin, the same decision as two
one-sided tests at 5%. Holm correction across the registered tests.
"""
import warnings
from dataclasses import dataclass

import numpy as np

NAMES = ["w", "acc_all_plus", "acc_all_minus", "acc_L_plus", "acc_L_minus", "acc_C_plus",
         "acc_C_minus", "delta_test", "LB", "S", "D", "wD", "I", "check_error"]


def _from_accuracies(w, a_all_p, a_all_m, a_L_p, a_L_m, a_C_p, a_C_m):
    out = dict(w=w, acc_all_plus=a_all_p, acc_all_minus=a_all_m, acc_L_plus=a_L_p,
               acc_L_minus=a_L_m, acc_C_plus=a_C_p, acc_C_minus=a_C_m)
    out["delta_test"] = a_all_p - a_C_p
    out["LB"] = a_L_p - a_L_m
    out["S"] = a_C_p - a_C_m
    out["D"] = a_L_m - a_C_m
    # w·D per replicate. The identity holds per replicate, so it also holds for
    # means over replicates of delta_test, I, wD and S, but not for mean(w) * mean(D)
    # when each replicate leaks a different share; aggregate wD, never the product.
    out["wD"] = w * out["D"]
    out["I"] = a_all_p - a_all_m
    out["check_error"] = out["delta_test"] - out["I"]
    return out


def _weighted(correct, mask, weights):
    """Weighted accuracy on a subset. correct, mask: (R, N); weights: (B, N) -> (B, R)."""
    num = weights @ (correct * mask).T
    den = weights @ mask.T
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def per_replicate(plus, minus, leaked, weights=None):
    """Every estimand per replicate, optionally under image weights.

    plus, minus, leaked: (R, N) arrays of 0/1 (correctness of f+ and f-, and
    the leaked mask). weights: (B, N) image weights, default all ones.
    Returns {name: (B, R) array}.
    """
    plus, minus, leaked = (np.atleast_2d(np.asarray(a, np.float64)) for a in (plus, minus, leaked))
    if weights is None:
        weights = np.ones((1, plus.shape[1]))
    clean, every = 1.0 - leaked, np.ones_like(leaked)
    w = (weights @ leaked.T) / (weights @ every.T)
    return _from_accuracies(
        w, _weighted(plus, every, weights), _weighted(minus, every, weights),
        _weighted(plus, leaked, weights), _weighted(minus, leaked, weights),
        _weighted(plus, clean, weights), _weighted(minus, clean, weights))


def identity_gap(est):
    """Δtest - (I + w·D - S): zero to floating-point precision whenever the inputs are consistent.

    Uses the wD term, so it is also zero for means over replicates.
    """
    return est["delta_test"] - (est["I"] + est["wD"] - est["S"])


def _check_inputs(plus, minus, leaked):
    """Fail fast on inputs that would make an estimand silently undefined."""
    plus, minus, leaked = (np.atleast_2d(np.asarray(a)) for a in (plus, minus, leaked))
    if not plus.shape == minus.shape == leaked.shape:
        raise ValueError(f"shapes differ: f+ {plus.shape}, f- {minus.shape}, leaked {leaked.shape}")
    for name, a in (("f+", plus), ("f-", minus), ("leaked", leaked)):
        if not np.isin(a, (0, 1)).all():
            raise ValueError(f"{name} must be 0/1 (correct or not; leaked or not)")
    bad = ~(leaked.astype(bool).any(axis=1) & ~leaked.astype(bool).all(axis=1))
    if bad.any():
        raise ValueError(f"replicates {np.nonzero(bad)[0].tolist()} have no leaked or no clean test image")


def point_estimates(plus, minus, leaked):
    """Mean over replicates of each estimand."""
    _check_inputs(plus, minus, leaked)
    return {k: float(np.mean(v)) for k, v in per_replicate(plus, minus, leaked).items()}


def resplit_gap(acc_random, acc_group):
    """G per replicate: accuracy under a random split minus under a group-disjoint split."""
    return np.asarray(acc_random, np.float64) - np.asarray(acc_group, np.float64)


@dataclass
class Bootstrap:
    estimate: dict      # point estimates
    draws: dict         # {name: (B,) resampled estimates}

    def interval(self, name, level=0.95):
        lo, hi = np.nanpercentile(self.draws[name], [50 * (1 - level), 50 * (1 + level)])
        return float(lo), float(hi)

    def p_below(self, name, value=0.0):
        """One-sided bootstrap p-value for 'the estimand is below value'."""
        d = self.draws[name]
        return float((1 + np.sum(d >= value)) / (1 + len(d)))

    def p_above(self, name, value=0.0):
        d = self.draws[name]
        return float((1 + np.sum(d <= value)) / (1 + len(d)))

    def equivalent(self, name, margin=0.01):
        """True if the 90% interval lies inside ±margin (TOST at 5%)."""
        lo, hi = self.interval(name, 0.90)
        return -margin < lo and hi < margin

    def p_equivalence(self, name, margin=0.01):
        """TOST p-value: the larger of the two one-sided p-values against ±margin."""
        return max(self.p_above(name, -margin), self.p_below(name, margin))


def cluster_bootstrap(plus, minus, leaked, groups, n_boot=2000, seed=0, block=200):
    """Cluster bootstrap over test-image groups, crossed with replicates.

    groups: length-N group id of each test image. Returns a Bootstrap.
    A resample that happens to draw no leaked (or no clean) group has no
    value for the estimands that need one; such draws are dropped from the
    intervals, and a warning says how many there were.
    """
    _check_inputs(plus, minus, leaked)
    if len(np.asarray(groups)) != np.atleast_2d(np.asarray(plus)).shape[1]:
        raise ValueError("groups needs one entry per test image")
    plus, minus, leaked = (np.atleast_2d(np.asarray(a, np.float64)) for a in (plus, minus, leaked))
    _, cluster = np.unique(np.asarray(groups), return_inverse=True)
    n_clusters, n_reps = cluster.max() + 1, plus.shape[0]
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in NAMES}
    for s in range(0, n_boot, block):
        b = min(block, n_boot - s)
        counts = np.stack([np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters)
                           for _ in range(b)])
        weights = counts[:, cluster].astype(np.float64)                     # (b, N)
        reps = rng.integers(0, n_reps, (b, n_reps))                           # replicate draws
        est = per_replicate(plus, minus, leaked, weights)
        for k in NAMES:
            draws[k].append(np.nanmean(np.take_along_axis(est[k], reps, axis=1), axis=1))
    draws = {k: np.concatenate(v) for k, v in draws.items()}
    n_nan = int(np.isnan(draws["LB"]).sum())
    if n_nan:
        warnings.warn(f"{n_nan} of {n_boot} bootstrap resamples had no leaked or no clean image")
    return Bootstrap(point_estimates(plus, minus, leaked), draws)


def cluster_bootstrap_ragged(replicates, n_boot=2000, seed=0, block=200):
    """cluster_bootstrap for replicates that each have their own test set (E2b's leaf split per seed).

    replicates: list of (plus, minus, leaked, groups), each four 1-D arrays over
    that replicate's test images. Each resample draws every group in the union
    of the replicates' test groups with replacement, once, and weights each
    replicate's images by their group's count, so a leaf that is in the test
    set of several replicates keeps one weight across them (the crossing of
    cluster_bootstrap); the replicates are redrawn independently, as there.
    With one shared test set this gives exactly cluster_bootstrap's draws.
    Point estimates are means over replicates of the per-replicate estimands.
    """
    reps = []
    for plus, minus, leaked, groups in replicates:
        _check_inputs(plus, minus, leaked)
        if len(np.asarray(groups)) != len(np.asarray(plus)):
            raise ValueError("groups needs one entry per test image")
        reps.append(tuple(np.asarray(a, np.float64) for a in (plus, minus, leaked)) + (np.asarray(groups),))
    universe, inverse = np.unique(np.concatenate([r[3] for r in reps]), return_inverse=True)
    cuts = np.cumsum([0] + [len(r[3]) for r in reps])
    cluster = [inverse[a:b] for a, b in zip(cuts[:-1], cuts[1:])]
    n_clusters, n_reps = len(universe), len(reps)
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in NAMES}
    for s in range(0, n_boot, block):
        b = min(block, n_boot - s)
        counts = np.stack([np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters)
                           for _ in range(b)])
        picks = rng.integers(0, n_reps, (b, n_reps))
        per = [per_replicate(p[None], m[None], l[None], counts[:, c].astype(np.float64))
               for (p, m, l, _), c in zip(reps, cluster)]
        for k in NAMES:
            est = np.concatenate([e[k] for e in per], axis=1)               # (b, R)
            draws[k].append(np.nanmean(np.take_along_axis(est, picks, axis=1), axis=1))
    draws = {k: np.concatenate(v) for k, v in draws.items()}
    n_nan = int(np.isnan(draws["LB"]).sum())
    if n_nan:
        warnings.warn(f"{n_nan} of {n_boot} bootstrap resamples had no leaked or no clean image")
    point = {k: float(np.mean([per_replicate(p[None], m[None], l[None])[k][0, 0] for p, m, l, _ in reps]))
             for k in NAMES}
    return Bootstrap(point, draws)


def holm(pvalues):
    """Holm-adjusted p-values, in the input order."""
    p = np.asarray(pvalues, np.float64)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj

"""T16: the identity holds to floating-point precision, and the statistics behave."""
import numpy as np
import pytest

from leakage import estimands as E


def random_run(n_reps=5, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    plus = rng.random((n_reps, n)) < 0.8
    minus = rng.random((n_reps, n)) < 0.7
    leaked = rng.random((n_reps, n)) < 0.1  # each replicate leaks its own set
    groups = rng.integers(0, n // 3, n)
    return plus, minus, leaked, groups


def test_identity_on_random_predictions():
    plus, minus, leaked, _ = random_run()
    est = E.per_replicate(plus, minus, leaked)
    assert np.abs(E.identity_gap(est)).max() < 1e-12
    assert np.abs(est["I"] - (est["w"] * est["LB"] + (1 - est["w"]) * est["S"])).max() < 1e-12
    assert np.abs(est["check_error"] - (est["w"] * est["D"] - est["S"])).max() < 1e-12


def test_identity_under_bootstrap_weights():
    plus, minus, leaked, _ = random_run(seed=1)
    weights = np.random.default_rng(2).poisson(1.0, (50, plus.shape[1])).astype(float)
    assert np.nanmax(np.abs(E.identity_gap(E.per_replicate(plus, minus, leaked, weights)))) < 1e-12


def test_hand_example():
    # 10 images, the first 2 leaked. f+ gets 9 right (both leaked), f- gets 6 (neither leaked).
    plus = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 0])
    minus = np.array([0, 0, 1, 1, 1, 1, 1, 1, 0, 0])
    leaked = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    e = E.point_estimates(plus, minus, leaked)
    assert e["w"] == pytest.approx(0.2)
    assert e["LB"] == pytest.approx(1.0)              # 2/2 - 0/2
    assert e["S"] == pytest.approx(7 / 8 - 6 / 8)
    assert e["D"] == pytest.approx(0 - 6 / 8)
    assert e["delta_test"] == pytest.approx(0.9 - 7 / 8)
    assert e["I"] == pytest.approx(0.9 - 0.6)


def test_bootstrap_finds_a_real_effect_and_an_equivalence():
    rng = np.random.default_rng(3)
    n, reps = 4000, 5
    leaked = np.zeros((reps, n), bool)
    leaked[:, :400] = True
    groups = np.arange(n) // 2
    minus = rng.random((reps, n)) < 0.7
    plus = minus.copy()
    plus[:, :400] = rng.random((reps, 400)) < 0.95   # the leak lifts L from 0.7 to 0.95
    boot = E.cluster_bootstrap(plus, minus, leaked, groups, n_boot=500)
    lo, hi = boot.interval("LB")
    assert lo > 0.15 and hi < 0.35
    assert boot.p_above("LB") < 0.01
    assert boot.equivalent("S", margin=0.01)          # f+ = f- on clean images
    assert boot.p_equivalence("S", margin=0.01) < 0.05
    assert not boot.equivalent("I", margin=0.01)


def test_bootstrap_is_repeatable():
    plus, minus, leaked, groups = random_run(n=500, seed=4)
    a = E.cluster_bootstrap(plus, minus, leaked, groups, n_boot=100, seed=7)
    b = E.cluster_bootstrap(plus, minus, leaked, groups, n_boot=100, seed=7)
    assert np.array_equal(a.draws["LB"], b.draws["LB"], equal_nan=True)


def test_holm():
    adj = E.holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])


def test_resplit_gap():
    assert np.allclose(E.resplit_gap([0.9, 0.8], [0.85, 0.8]), [0.05, 0.0])


def test_identity_holds_for_means_over_replicates():
    # Each replicate leaks a different share, so mean(w) * mean(D) is not mean(w * D).
    plus, minus, leaked, _ = random_run(seed=5)
    leaked[0, :] = np.random.default_rng(6).random(leaked.shape[1]) < 0.4
    e = E.point_estimates(plus, minus, leaked)
    assert abs(E.identity_gap(e)) < 1e-12
    assert abs(e["delta_test"] - (e["I"] + e["w"] * e["D"] - e["S"])) > 1e-6


def test_estimates_refuse_a_replicate_without_leaks():
    plus, minus, leaked, groups = random_run(seed=8)
    leaked[2] = False
    with pytest.raises(ValueError, match="no leaked"):
        E.point_estimates(plus, minus, leaked)
    with pytest.raises(ValueError, match="no leaked"):
        E.cluster_bootstrap(plus, minus, leaked, groups, n_boot=10)
    with pytest.raises(ValueError, match="0/1"):
        E.point_estimates(plus * 2, minus, leaked | True)


def test_ragged_bootstrap_equals_shared_one_on_a_shared_test_set():
    rng = np.random.default_rng(3)
    R, N = 4, 300
    plus, minus = rng.integers(0, 2, (R, N)), rng.integers(0, 2, (R, N))
    leaked = (rng.random((R, N)) < 0.2).astype(int)
    groups = rng.integers(0, 120, N).astype(str)
    shared = E.cluster_bootstrap(plus, minus, leaked, groups, n_boot=300, seed=7)
    ragged = E.cluster_bootstrap_ragged([(plus[r], minus[r], leaked[r], groups) for r in range(R)],
                                                n_boot=300, seed=7)
    for k in E.NAMES:
        assert np.allclose(shared.draws[k], ragged.draws[k], equal_nan=True), k
        assert np.isclose(shared.estimate[k], ragged.estimate[k]), k


def test_ragged_bootstrap_with_different_test_sets():
    rng = np.random.default_rng(4)
    reps = []
    for r in range(5):
        n = int(rng.integers(150, 250))
        groups = rng.choice(np.arange(400), size=n).astype(str)    # overlapping leaves across replicates
        leaked = (rng.random(n) < 0.15).astype(int)
        leaked[0], leaked[1] = 1, 0
        reps.append((rng.integers(0, 2, n), rng.integers(0, 2, n), leaked, groups))
    b = E.cluster_bootstrap_ragged(reps, n_boot=400, seed=0)
    want = np.mean([E.per_replicate(p, m, l)["LB"][0, 0] for p, m, l, _ in reps])
    assert np.isclose(b.estimate["LB"], want)
    gap = b.draws["delta_test"] - (b.draws["I"] + b.draws["wD"] - b.draws["S"])
    assert np.nanmax(np.abs(gap)) < 1e-12
    lo, hi = b.interval("LB")
    assert lo <= b.estimate["LB"] <= hi

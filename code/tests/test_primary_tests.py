"""T36: the registered tests' bootstrap, p-values and decision rules (code/scripts/t36_primary_tests.py)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import t36_primary_tests as t36  # noqa: E402
from leakage import estimands  # noqa: E402


def cell(seed, n=300, n_groups=120, reps=4, shift=0.0):
    rng = np.random.default_rng(seed)
    out = []
    for r in range(reps):
        groups = rng.integers(0, n_groups, n)
        leaked = np.isin(groups, rng.choice(n_groups, 15, replace=False)).astype(float)
        minus = (rng.random(n) < 0.8).astype(float)
        plus = np.where(leaked == 1, (rng.random(n) < 0.95 - shift).astype(float), minus)
        out.append((plus, minus, leaked, groups))
    return out


def test_one_cell_gives_exactly_the_ragged_bootstrap():
    reps = cell(1)
    ((point, draws),) = t36.joint_bootstrap([reps], n_boot=400, seed=3)
    b = estimands.cluster_bootstrap_ragged(reps, n_boot=400, seed=3)
    for k in estimands.NAMES:
        np.testing.assert_allclose(draws[k], b.draws[k], equal_nan=True)
        assert point[k] == pytest.approx(b.estimate[k])


def test_a_cell_paired_with_itself_differs_by_exactly_zero():
    reps = cell(2)
    (pa, da), (pb, db) = t36.joint_bootstrap([reps, reps], n_boot=300)
    assert np.all(da["LB"] - db["LB"] == 0) and pa["LB"] == pb["LB"]


def test_paired_cells_must_share_their_test_groups():
    a, b = cell(3), cell(4)
    with pytest.raises(AssertionError, match="same test groups"):
        t36.joint_bootstrap([a, b], n_boot=10)


def test_a_real_contrast_is_found():
    strong = cell(5)
    weak = [(np.where(l == 1, m, p), m, l, g) for p, m, l, g in strong]  # same images, no leak benefit
    (_, ds), (_, dw) = t36.joint_bootstrap([strong, weak], n_boot=500)
    assert t36.p_tail(ds["LB"] - dw["LB"], "above") < 0.05
    assert t36.p_tail(ds["LB"] - dw["LB"], "below") > 0.95


def test_p_values_ignore_draws_with_no_value():
    d = np.array([1.0, 2.0, np.nan, 3.0])
    assert t36.p_tail(d, "above") == pytest.approx(1 / 4)  # no draw at or below 0, 3 valid draws
    assert t36.p_tail(d, "below") == pytest.approx(4 / 4)
    near = np.random.default_rng(0).normal(0, 0.002, 2000)
    assert t36.p_tost(near, 0.02) < 0.01 and t36.p_tost(near + 0.05, 0.02) > 0.99


def test_p7_reads_three_ways_and_a_missing_test_counts_as_p_1():
    row = lambda **k: SimpleNamespace(**({"status": "run", "kind": "tost", "lo95": -0.01, "hi95": 0.01,
                                          "p_holm": 0.5} | k))
    assert t36.outcome(row(p_holm=0.01)) == "equivalent"
    assert t36.outcome(row(lo95=0.025, hi95=0.06)) == "not replicated"
    assert t36.outcome(row(lo95=0.01, hi95=0.03)) == "inconclusive"
    assert t36.outcome(row(status="not run")) == "not run"
    assert t36.outcome(row(kind="below", p_holm=0.04)) == "pass"
    adj = estimands.holm([0.001, 0.02, 1.0])  # a test not run still takes its place in the family
    assert adj[0] == pytest.approx(0.003) and adj[1] == pytest.approx(0.04)


def test_the_anchor_set_is_the_460_images_it_reported():
    import pandas as pd
    paths = pd.read_csv(t36.ANCHOR).test_path
    assert t36.anchor_mask(paths).sum() == 460 and len(paths) == 1600


def test_registered_seeds():
    seeds = t36.registered_seeds()
    assert seeds[("e1_cifar10_random", "ft_std")] == list(range(18))
    assert seeds[("e2a_cifar10_tint0.95", "ft_std")] == list(range(18))
    assert seeds[("e3_brain_mri", "ft_std")] == list(range(5))
    assert {c for _, cells, _, _ in t36.TESTS for c in cells} <= {name for name, _ in seeds}

"""T37-T39: the exhibits' per-cell bootstrap and Table II's registered verdict rules."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import exhibits  # noqa: E402
import t39_table2 as t39  # noqa: E402
from leakage import estimands  # noqa: E402


def record(seed, n=200, n_groups=80):
    rng = np.random.default_rng(seed)
    groups = rng.integers(0, n_groups, n)
    leaked = np.isin(groups, rng.choice(n_groups, 12, replace=False))
    y = rng.integers(0, 4, n)
    minus = np.where(rng.random(n) < 0.8, y, (y + 1) % 4)
    plus = np.where(leaked & (rng.random(n) < 0.9), y, minus)
    rec = {"seed": seed, "run_id": f"x_s{seed}", "test": {"label": y.tolist(), "group_id": groups.tolist(),
           "leaked": leaked.tolist(), "path": [f"p{i}" for i in range(n)]},
           "pred": {"plus": plus.tolist(), "minus": minus.tolist()}}
    per = estimands.per_replicate((plus == y)[None], (minus == y)[None], leaked[None])
    rec["estimands"] = {k: float(per[k][0, 0]) for k in ("w", "delta_test", "I", "LB", "D", "S")}
    return rec


def test_summary_matches_the_bootstrap_and_keeps_the_identity():
    recs = [record(s) for s in range(3)]
    row = exhibits.summarise("e1_cifar10_hard", "ft_std", recs, [3, 4], n_boot=200)
    b = estimands.cluster_bootstrap_ragged(exhibits.replicates(recs), n_boot=200, seed=0)
    assert row["status"] == "partial" and row["missing"] == "3,4" and row["seeds"] == "0,1,2"
    assert row["LB"] == pytest.approx(b.estimate["LB"])
    assert row["LB_lo"] == pytest.approx(np.nanpercentile(b.draws["LB"], 2.5))
    assert row["LB_lo"] <= row["LB_lo90"] <= row["LB"] <= row["LB_hi90"] <= row["LB_hi"]
    assert row["delta_test"] == pytest.approx(row["I"] + row["wD"] - row["S"])


def test_summary_refuses_a_record_whose_stored_estimands_differ():
    recs = [record(0)]
    recs[0]["estimands"]["LB"] += 0.01
    with pytest.raises(AssertionError, match="LB differs"):
        exhibits.summarise("e1_cifar10_hard", "ft_std", recs, [], n_boot=50)


def iv(k, lo, hi, lo90=None, hi90=None):
    return {f"{k}_lo": lo, f"{k}_hi": hi, f"{k}_lo90": lo if lo90 is None else lo90,
            f"{k}_hi90": hi if hi90 is None else hi90}


@pytest.mark.parametrize("lo,hi,state", [(-0.03, -0.01, "holds"), (0.01, 0.03, "fails"), (-0.01, 0.01, "open")])
def test_below_zero(lo, hi, state):
    assert t39.below_zero(iv("D", lo, hi), "D") == state
    assert t39.above_zero(iv("D", -hi, -lo), "D") == state


@pytest.mark.parametrize("lo90,hi90,state", [(-0.019, 0.019, "holds"), (0.021, 0.05, "fails"),
                                               (-0.05, -0.021, "fails"), (-0.01, 0.03, "open")])
def test_near_zero_uses_the_90_percent_interval_and_two_points(lo90, hi90, state):
    assert t39.near_zero(iv("LB", -0.5, 0.5, lo90, hi90), "LB") == state  # the 95% interval plays no part


@pytest.mark.parametrize("lo,hi,state", [(0.97, 0.99, "holds"), (0.90, 0.969, "fails"), (0.96, 0.98, "open")])
def test_near_one(lo, hi, state):
    assert t39.near_one(iv("acc_L_minus", lo, hi), "acc_L_minus") == state


@pytest.mark.parametrize("parts,v", [(["holds", "holds"], "supported"), (["holds", "fails"], "ruled out"),
                                     (["pending", "fails"], "ruled out"), (["holds", "pending"], "pending"),
                                     (["holds", "open"], "unclear")])
def test_verdict(parts, v):
    assert t39.verdict(parts) == v


def test_missing_learners_leave_verdicts_pending_unless_a_part_fails():
    one_nn = iv("LB", 0.12, 0.17, 0.125, 0.165)  # clearly above zero, and clearly not near zero
    v = t39.verdicts({"1nn": one_nn}, gap=None)
    assert v["The 12-epoch recipe does not memorize"][0] == "pending"
    assert v["Shortcuts already solve the task"][0] == "ruled out"
    assert v["Leaked images are harder"][0] == "pending"

"""P1 checks on synthetic degrees only."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.pose_mae import p1


def _panel():
    rows = [dict(user="a", stage="s"), dict(user="a", stage="t"),
            dict(user="b", stage="s"), dict(user="c", stage="z")]
    valid = np.zeros((4, 160), bool)
    err = np.full((4, 160, 2), np.nan)
    for w, t, e in [(0, 6, [1, 3]), (0, 153, [3, 5]), (1, 9, [3, 3]), (2, 11, [5, 9]),
                    (3, 5, [999, 999]), (3, 154, [999, 999])]:
        err[w, t] = e
        valid[w, t] = True
    y = np.full_like(err, np.nan)
    y[valid] = [10, -2]
    return dict(rows=rows, joints=["x", "y"], valid=valid, y=y,
                fm=y + err, raw=y - err, ema=y + 1)


CONDITION = ["User", "User-Stage", "User", "User-Stage"]
MEAN = [10, 2]


def test_common_support_and_joint_sums():
    result = p1.analyze(_panel(), CONDITION, MEAN)
    json.dumps(result, allow_nan=False)
    overall = result["all"]
    assert (overall["windows"], overall["supported_windows"], overall["users"]) == (4, 3, 2)
    assert (overall["valid_patches"], overall["elements"]) == (4, 8)
    assert overall["per_user"]["a"]["elements"] == 6
    assert result["by_condition"]["User-Stage"]["weight_in_full_macro"] == pytest.approx(1/6)
    assert result["by_condition"]["User"]["weight_in_full_macro"] == pytest.approx(5/6)
    assert overall["per_user"]["c"]["mae_deg"]["fm"] is None
    assert overall["models"]["fm"] == dict(macro_deg=5, pooled_deg=4,
                                         macro_ci95_deg=[3, 7], pooled_ci95_deg=[3, 7])
    assert overall["models"]["raw"] == overall["models"]["fm"]
    assert overall["models"]["fm_raw_half"]["macro_deg"] == 0  # average before absolute value
    assert overall["models"]["ema"]["macro_deg"] == 1
    assert overall["models"]["train_mean"]["macro_deg"] == 2
    assert result["train_median"]["status"] == "unavailable"
    x, y = (result["by_joint"][j] for j in ("x", "y"))
    assert x["elements"] == y["elements"] == 4
    assert x["models"]["fm"]["macro_deg"] == pytest.approx(11/3)
    assert y["models"]["fm"]["pooled_deg"] == 5


def test_support_by_condition_and_stage():
    result = p1.analyze(_panel(), CONDITION, MEAN)
    assert result["by_condition"]["User"] == result["by_stage"]["s"]
    held = result["by_condition"]["User-Stage"]
    assert held["windows"] == 2 and held["supported_windows"] == 1
    assert held["status"] == "single_user"
    assert held["models"]["fm"]["macro_deg"] == 3
    assert held["models"]["fm"]["macro_ci95_deg"] is None
    empty = result["by_stage"]["z"]
    assert empty["status"] == "no_support" and empty["elements"] == 0
    assert all(v is None for v in empty["models"]["fm"].values())
    assert p1.analyze(_panel(), ["User"] * 4, MEAN)["by_condition"]["User-Stage"]["windows"] == 0


def test_cluster_bootstrap_reweights_pooled_denominator():
    counts = np.arange(1, 8)
    errors = counts ** 2
    totals = np.tile(errors[:, None], (1, len(p1.MODELS)))
    got = p1._estimates(totals, counts)["fm"]
    idx = np.random.default_rng(20261221).integers(7, size=(10000, 7))
    for metric, sample in [
        ("macro", (errors[idx] / counts[idx]).mean(axis=1)),
        ("pooled", errors[idx].sum(axis=1) / counts[idx].sum(axis=1)),
    ]:
        np.testing.assert_allclose(got[metric + "_ci95_deg"], np.quantile(sample, [.025, .975]))


@pytest.mark.parametrize("defect", ["condition", "length", "shape", "mask", "mean", "missing"])
def test_reject_misaligned_inputs(defect):
    panel, cond, mean = _panel(), CONDITION.copy(), MEAN.copy()
    if defect == "condition":
        cond[0] = "unknown"
    if defect == "length":
        cond.pop()
    if defect == "shape":
        panel["raw"] = panel["raw"][:, 6:154]
    if defect == "mask":
        panel["valid"] = panel["valid"].astype(int)
    if defect == "mean":
        mean[1] = np.nan
    if defect == "missing":
        panel["ema"][0, 6, 0] = np.nan
    with pytest.raises(ValueError):
        p1.analyze(panel, cond, mean)

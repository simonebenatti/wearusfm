"""Synthetic tests for the predeclared P4 comparison, without model inference."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.pose_p4 import metrics as M


def _panel():
    # Varied scales per user and per joint. The teacher follows half the
    # excursion and has a constant error in the positive direction.
    x = np.arange(1, 16, dtype=float)
    scale = np.arange(1, 21, dtype=float) / 1000
    y = np.full((15, 160, 20), np.nan)
    valid = np.zeros((15, 160), bool)
    y[:, 6] = -x[:, None] * scale
    y[:, 153] = x[:, None] * scale
    valid[:, [6, 153]] = True
    models = dict(teacher=.5*y + .4, mse=.5*y + .3, l1=0*y + .1)
    return dict(y=y, predictions=models, valid=valid, users=[f"u{i:02}" for i in range(15)],
                pose_var=np.full(15, 0.2574231028556824), std=scale, selected="mse")


@pytest.mark.parametrize("arm", ["mse", "l1"])
def test_local_reconstruction_after_json_round_trip(arm):
    from scripts.pose_p4.verify import recalculate

    data = _panel()
    data["selected"] = arm
    r = json.loads(json.dumps(M.evaluate(**data), sort_keys=True, allow_nan=False))
    recalculate(r, arm)
    r["promote"] = not r["promote"]
    with pytest.raises(ValueError, match="decision"):
        recalculate(r, arm)
    r["comparisons"]["l1_minus_mse"]["G_percent"]["ci95"][0] += .01
    with pytest.raises(AssertionError):
        recalculate(r, arm)


def test_only_locked_primary_can_be_promoted_and_both_gates_are_needed():
    data = _panel()
    r = M.evaluate(**data)
    json.dumps(r, allow_nan=False)
    assert r["primary"] == "mse_minus_teacher" and r["promote"]
    assert r["levels"]["teacher"]["E_dyn"]["point"] == pytest.approx(.25)
    assert r["levels"]["l1"]["E_dyn"]["point"] == pytest.approx(1)
    good = r["comparisons"]["mse_minus_teacher"]
    assert good["delta_mae_deg"]["point"] == pytest.approx(np.rad2deg(-.1))
    assert good["G_percent"]["point"] == pytest.approx(0, abs=1e-8)
    assert good["dynamics_decision"] == "non_inferior" and good["primary"]
    assert good["ci_supports_benefit_margin"]
    bad = r["comparisons"]["l1_minus_teacher"]
    assert bad["mae_decision"] == "practical_benefit" and not bad["primary"]
    assert bad["dynamics_decision"] == "worse_beyond_margin"
    assert bad["G_percent"]["point"] == pytest.approx(-300)
    # A successful rival has no role in the primary decision.
    data["selected"] = "l1"
    assert not M.evaluate(**data)["promote"]
    data["predictions"]["l1"] = .9 * data["y"] + .4
    improved_movement = M.evaluate(**data)
    assert improved_movement["comparisons"]["l1_minus_teacher"]["dynamics_decision"] == "non_inferior"
    assert not improved_movement["promote"]


def test_p1_weights_common_crop_and_singletons_against_manual_counts():
    d = _panel()
    # User 0 gets one additional singleton, a low-variance pair and an empty
    # crop. Even a declared dynamic singleton cannot enter the centered sums.
    d["users"] += ["u00"] * 3
    d["valid"] = np.pad(d["valid"], ((0, 3), (0, 0)))
    d["valid"][15, 6] = True
    d["valid"][16, 10:12] = True
    d["valid"][:, [5, 154]] = True
    d["pose_var"] = np.r_[d["pose_var"], 1., 0., np.nan]
    d["y"] = np.concatenate((d["y"], np.zeros((3, 160, 20))))
    for m, p in d["predictions"].items():
        d["predictions"][m] = np.concatenate((p, np.ones((3, 160, 20))))
    # A negative singleton and opposite joint biases test level reduction.
    # In the last supported pair, signed sums [1, -3] average to 2 in
    # absolute value, while pointwise absolute sums [3, 3] average to 3.
    d["predictions"]["l1"][15, 6] = -1
    d["predictions"]["l1"][16, 10:12, :10] = np.array([-1, 2])[:, None]
    d["predictions"]["l1"][16, 10:12, 10:] = np.array([-1, -2])[:, None]
    r = M.evaluate(**d)
    row = r["per_user"]["u00"]
    assert row["elements"] == 100 and row["dynamic_elements"] == 40
    assert row["dynamic_windows"] == 1 and row["supported_windows"] == 3
    altered = (.4 * 2 + 3) / 5
    assert row["mae_deg"]["teacher"] == pytest.approx(np.rad2deg(altered))
    l1_level = (.1 * 2 + 1 + 2) / 5
    assert row["level_mae_deg"]["l1"] == pytest.approx(np.rad2deg(l1_level))
    assert r["levels"]["l1"]["level_mae_deg"]["point"] == pytest.approx(np.rad2deg((14*.1 + l1_level)/15))
    assert r["levels"]["teacher"]["mae_deg"]["point"] == pytest.approx(np.rad2deg((14*.4 + altered)/15))
    assert r["levels"]["teacher"]["E_dyn"]["point"] == pytest.approx(.25)


def test_paired_resampling_reaggregates_dynamic_sums_and_uses_train_scales():
    d = _panel()
    # Nonuniform joint errors require per-joint standardization in E_dyn.
    x = np.arange(1, 16, dtype=float)
    d["predictions"]["l1"] = d["y"].copy()
    d["predictions"]["l1"][:, :, 0] *= 1 + x[:, None] / 10
    d["predictions"]["mse"] = .5 * d["y"] + x[:, None, None] / 10
    for k in ("valid", "pose_var", "users", "y"):
        d[k] = d[k][::-1]
    d["predictions"] = {m: v[::-1] for m, v in d["predictions"].items()}
    report = M.evaluate(**d)
    draws = np.random.default_rng(20261221).integers(15, size=(10000, 15))
    assert report["bootstrap"]["draw_sha256"] == hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest()
    # Teacher and MSE share E_dyn=.25. L1 errs on just one of 20 joints.
    edyn = ((x**2 * (x/10)**2)[draws].sum(1) / (20*(x**2)[draws].sum(1)))
    gain = 100 * (1 - edyn/.25)
    c = report["comparisons"]["l1_minus_mse"]
    np.testing.assert_allclose(c["G_percent"]["ci95"], np.quantile(gain, [.025, .975]))
    mae = np.rad2deg(x**2/10 * .001/20 - x/10)
    np.testing.assert_allclose(c["delta_mae_deg"]["ci95"], np.quantile(mae[draws].mean(1), [.025, .975]))


@pytest.mark.parametrize("defect", ["target", "reference"])
def test_any_undefined_draw_invalidates_gain_even_with_finite_point(defect):
    d = _panel()
    # Only one user makes the relevant denominator nonzero.
    if defect == "target":
        d["pose_var"][1:] = np.nan
    else:
        d["predictions"]["teacher"][1:] = d["y"][1:]
    result = M.evaluate(**d)
    outcome = result["comparisons"][result["primary"]]
    gain = outcome["G_percent"]
    assert outcome["dynamics_decision"] == "not_evaluable"
    assert not outcome["evaluable"] and not result["promote"]
    assert gain["ci95"] is None and gain["point"] is not None
    idx = np.random.default_rng(20261221).integers(15, size=(10000, 15))
    assert gain["invalid_replicates"] == (idx != 0).all(axis=1).sum() > 0
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("d,ci,expected", [
    (-.3, [-.5, -.01], "practical_benefit"), (.3, [.01, .5], "practical_harm"),
    (-.3, [-.5, 0], "inconclusive"), (.3, [0, .5], "inconclusive"),
    (-.29, [-.4, -.1], "small_resolved"), (.29, [.1, .4], "small_resolved")])
def test_mae_margins(d, ci, expected):
    out = M._verdict(dict(point=d, ci95=ci), dict(evaluable=True, ci95=[-1, 1]))
    assert out["mae_decision"] == expected
    assert not out["ci_supports_benefit_margin"] and not out["ci_supports_harm_margin"]


@pytest.mark.parametrize("ci,expected", [
    ([-2, 0], "non_inferiority_not_shown"), ([-3, -2], "non_inferiority_not_shown"),
    ([-1.999, 0], "non_inferior"), ([-4, -2.001], "worse_beyond_margin")])
def test_dynamic_margin_is_strict(ci, expected):
    out = M._verdict(dict(point=-.45, ci95=[-.6, -.3]), dict(evaluable=True, ci95=ci))
    assert out["dynamics_decision"] == expected
    assert out["ci_supports_benefit_margin"]


@pytest.mark.parametrize("defect", ["support", "shape", "mask", "user", "selection", "scale", "missing"])
def test_guard_inputs(defect):
    d = _panel()
    if defect == "support":
        d["pose_var"][0] = 0
        d["predictions"]["l1"][0, 6, 10] = np.nan
    elif defect == "shape":
        d["predictions"]["teacher"] = d["y"][:, 6:154]
    elif defect == "mask":
        d["valid"] = d["valid"].astype(int)
    elif defect == "user":
        d["users"][0] = "u01"
    elif defect == "selection":
        d["selected"] = "teacher"
    elif defect == "scale":
        d["std"][2] = 0.
    else:
        d["valid"][2] = False
    with pytest.raises(ValueError):
        M.evaluate(**d)

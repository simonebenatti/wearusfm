"""Synthetic-only tests for paired pose peak diagnostics."""
import json

import numpy as np
import pytest

from scripts.trajectory_pose import peaks


def _panel(n=1, joints=("a",)):
    panel = dict(rows=[{"user": f"u{i}"} for i in range(n)], joints=list(joints),
                 valid=np.ones((n, 160), bool))
    for model in ("y", *peaks.MODELS):
        panel[model] = np.zeros((n, 160, len(joints)), dtype=float)
    return panel


def _pulse(center, height=20.):
    return height * np.maximum(0., 1 - np.abs(np.arange(36) - center) / 4.)


def test_paired_overshoot_and_lag_are_separate_from_signed_bias():
    d = _panel()
    d["y"][0, 8:44, 0] = _pulse(16)
    d["fm"][0, 8:44, 0] = 3. + _pulse(18, 12.)
    d["raw"][0, 8:44, 0] = _pulse(15, 25.)
    d["ema"][:] = d["y"]
    result = peaks.analyze(d, [0])
    json.dumps(result, allow_nan=False)
    out = result["u0"]["main"]
    f = out["fm"]
    assert f["n"] == f["max_eligible"] == f["max_detected"] == 1
    assert f["min_eligible"] == 0  # earliest minimum is on the block boundary
    assert f["bias_max"] == -11.
    assert f["bias_min"] == 3.
    assert f["bias_mean"] == pytest.approx(3. - 8 * 4 / 36)
    assert (f["range_y"], f["range_sync"], f["range_free"]) == (20., 6., 12.)
    assert f["abs_range_error"] == 14.
    assert f["max_lag_ms"] == f["max_abs_lag_ms"] == 50
    assert out["raw"]["max_lag_ms"] == -25
    assert out["raw"]["max_abs_lag_ms"] == 25
    assert out["raw"]["range_free"] == 25.
    assert out["ema"]["max_detected"] == 1
    assert out["ema"]["max_lag_ms"] == out["ema"]["abs_range_error"] == 0.
    assert out["ema"]["range_sync"] == out["ema"]["range_y"] == out["ema"]["range_free"]


def test_negative_peak_and_missing_timing_do_not_discard_range():
    d = _panel()
    d["y"][0, 44:80, 0] = -_pulse(20)
    d["fm"][0, 44:80, 0] = -_pulse(18, 10.)
    d["raw"][0, 44:80, 0] = -_pulse(28)  # 200 ms, on the search boundary
    d["ema"][0, 44:80, 0] = -_pulse(19, 1.99)  # too shallow
    out = peaks.analyze(d, [0])["u0"]["main"]
    assert out["fm"]["bias_min"] == 15.
    assert out["fm"]["min_detected"] == 1
    assert out["fm"]["min_lag_ms"] == -50
    for model in ("raw", "ema"):
        assert out[model]["n"] == out[model]["min_eligible"] == 1
        assert out[model]["min_detected"] == 0
        assert out[model]["range_free"] > 0.


def test_disjoint_complete_blocks_and_kept_window_mask():
    d = _panel(2, ("a", "b"))
    for offset in (8, 44, 80, 116):
        d["y"][:, offset:offset + 36, 0] = _pulse(8)
    d["y"][:, 6:8, 1] = 90.
    d["y"][:, 152:154, 1] = 90.
    d["valid"][0, 79] = False  # reject second block even though the peak is earlier
    for model in ("y", *peaks.MODELS):
        d[model][0, 79, :] = np.nan
    out = peaks.analyze(d, [0])
    assert out["u1"]["main"]["fm"]["n"] == 0
    assert out["u0"]["b"]["fm"]["n"] == 0
    assert out["u0"]["main"] == out["u0"]["a"]
    for model in peaks.MODELS:
        s = out["u0"]["main"][model]
        assert s["n"] == s["max_eligible"] == 3
        assert s["max_detected"] == 0
    d["raw"][0, 8, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        peaks.analyze(d, [0])


def test_thresholds_speed_subgroups_and_ties():
    d = _panel(joints=("a", "b", "c", "d"))
    for j, height in enumerate((5., 10., 15., 4.99)):
        d["y"][0, 80:116, j] = _pulse(10, height)
    d["y"][0, 91, 2] = 15.  # high tie at 10 and 11
    d["fm"][0, 80:116, 2] = _pulse(12, 8.)
    d["fm"][0, 93, 2] = 8.  # prediction tie at 12 and 13
    out = peaks.analyze(d, [0])["u0"]
    assert [out[g]["fm"]["n"] for g in ("sens5", "main", "sens15")] == [3, 2, 1]
    assert out["slow"] == out["b"]
    assert out["fast"] == out["c"]
    assert "max_eligible" not in out["sens15"]["raw"]
    assert out["c"]["fm"]["max_lag_ms"] == 50
    assert out["c"]["fm"]["range_sync"] == 4.


@pytest.mark.parametrize("index,eligible", [(7, 0), (8, 1), (27, 1), (28, 0)])
def test_true_extremum_requires_both_sides(index, eligible):
    d = _panel()
    d["y"][0, 8:44, 0] = _pulse(index)
    d["fm"][:] = d["y"]
    s = peaks.analyze(d, [0])["u0"]["main"]["fm"]
    assert s["n"] == 1
    assert s["max_eligible"] == s["max_detected"] == eligible


def test_no_peak_timing_if_only_one_sided_fall_and_no_duplicate_windows():
    d = _panel()
    d["y"][0, 8:44, 0] = np.r_[np.zeros(12), 20., np.full(23, 16.)]
    s = peaks.analyze(d, [0])["u0"]["main"]["fm"]
    assert s["n"] == 1 and s["max_eligible"] == 0
    with pytest.raises(ValueError, match="unique"):
        peaks.analyze(d, [0, 0])

"""Synthetic poses only. All positions are in degrees."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from trajectory_pose import context as C


def _panel(*starts):
    rows = [dict(user="a", recording=0, stem="s", start=s, fs=2000) for s in starts]
    panel = dict(rows=rows, joints=["j1", "j2"], valid=np.ones((len(rows), 160), bool))
    for model in ("y", "fm", "raw", "ema"):
        panel[model] = np.zeros((len(rows), 160, 2))
    for m in ("raw", "ema"):
        panel[m][:, :6] = np.nan
        panel[m][:, 154:] = np.nan
    return panel


def test_band_counts_and_absolute_error_ignore_invalid_not_zero():
    p = _panel(0, 8000)
    p["valid"][0, 5] = False
    p["fm"][0, 5] = np.nan
    p["fm"][0, 4] = -3, 5
    p["fm"][1, 154] = 4, -5
    p["ema"][1, 140] = 8, 2
    result = C.analyze(p, [0, 1])
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    bands = result["a"]["bands"]
    assert bands["first6"] == {"fm": {"n": 22, "abs": 8}}
    assert bands["last6"] == {"fm": {"n": 24, "abs": 9}}
    assert bands["next14"]["raw"] == {"n": 56, "abs": 0}
    assert bands["prev14"]["ema"] == {"n": 56, "abs": 10}
    assert bands["middle120"]["fm"] == {"n": 480, "abs": 0}
    assert result["a"]["pairs"]["outer6"]["candidate_times"] == 0


def test_overlap_uses_all_rows_respects_outside_crop_and_same_time():
    p = _panel(0, 2000)
    for i, start in enumerate((0, 40)):
        p["y"][i] = (start + np.arange(160))[:, None]
        for m in C.MODELS:
            p[m][i] += p["y"][i] + np.where(C.DIST < 20, -4., 1.)[:, None]
    result = C.analyze(p, [0])["a"]["pairs"]
    outer, inner = result["outer6"], result["inner14"]
    assert outer["candidate_times"] == outer["matched_times"] == 12
    assert inner["candidate_times"] == inner["matched_times"] == 28
    assert "raw" not in outer and "ema" not in outer
    assert outer["fm"] == dict(n=24, edge_abs=96, interior_abs=24)
    for m in C.MODELS:
        assert inner[m] == dict(n=56, edge_abs=224, interior_abs=56)


def test_disagreement_and_two_invalids_each_counted_once():
    p = _panel(0, 2000)
    p["valid"][1, :2] = False
    p["valid"][0, 41] = False
    p["y"][1, 2, 1] = 1e-14
    p["fm"][1, :3] = 800
    outer = C.analyze(p, [0])["a"]["pairs"]["outer6"]
    assert outer["candidate_times"] == 12
    assert outer["target_mismatch"] == outer["mask_mismatch"] == outer["both_invalid"] == 1
    assert outer["matched_times"] == 9
    assert outer["fm"] == dict(n=18, edge_abs=0., interior_abs=0.)


@pytest.mark.parametrize("change", [{"stem": "other"}, {"user": "b"}, {"recording": 1},
                                    {"start": 2001}])
def test_no_pair_across_recordings_users_or_different_sample_grid(change):
    p = _panel(0, 2000)
    p["rows"][1].update(change)
    for info in C.analyze(p, [0]).values():
        assert all(g["candidate_times"] == 0 for g in info["pairs"].values())


@pytest.mark.parametrize("edge,expected_edge", [([10, 149], 149), ([10, 149, 2], 2)])
def test_choose_one_pair_at_an_instant_with_multiple_views(edge, expected_edge):
    patch = edge + [79, 80, 90]
    p = _panel(*(10000 - j * 50 for j in patch))
    p["valid"][:] = False
    for i, j in enumerate(patch):
        p["valid"][i, j] = True
        p["fm"][i, j] = j
    pairs = C.analyze(p, [0])["a"]["pairs"]
    assert sum(g["matched_times"] for g in pairs.values()) == 1
    band = "inner14" if expected_edge >= 6 else "outer6"
    assert pairs[band]["fm"] == dict(n=2, edge_abs=2 * expected_edge, interior_abs=160)


def test_rest_separates_bias_residual_motion_and_centered_differences():
    p = _panel(0)
    p["valid"][:] = False
    p["valid"][0, 6:36] = True
    p["valid"][0, 20] = False  # removes the entire second block
    p["valid"][0, 146:154] = True  # final eight patches do not make a block
    p["y"][0, 6:16, 0] = np.tile([0, 2], 5)
    p["y"][0, 6:16, 1] = np.linspace(0, 10, 10)
    p["y"][0, 26:36] = np.linspace(0, 4, 10)[:, None]  # neither group
    p["fm"][0, 6:16, 0] = 5
    p["fm"][0, 6:16, 1] = p["y"][0, 6:16, 1] + np.arange(10)
    blocks = C.analyze(p, [0])["a"]["blocks"]
    rest, moving = blocks["rest"]["fm"], blocks["moving"]["fm"]
    assert rest["n"] == moving["n"] == 1
    assert rest["abs_bias"] == 4 and rest["p_ss"] == 0
    assert rest["err_ss"] == rest["y_ss"] == 10
    assert rest["err_diff_ss"] == pytest.approx(36 - 4/9)
    assert moving["abs_bias"] == pytest.approx(4.5)
    assert moving["err_ss"] == pytest.approx(82.5)
    assert moving["err_diff_ss"] == pytest.approx(0, abs=1e-24)


def test_reject_overlaps_and_predictions_missing_on_required_support():
    p = _panel(0, 1000)
    with pytest.raises(ValueError, match="overlap"):
        C.analyze(p, [0, 1])
    p["raw"][0, 153] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        C.analyze(p, [0])

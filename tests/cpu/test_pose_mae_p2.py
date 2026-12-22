"""Synthetic-only tests for paired, masked diagnostic controls."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.pose_mae import p2


def sample(n, j=2):
    rows = [dict(user="u", session="s1", stem=f"r{i}", start=0, side="left") for i in range(n)]
    shape = n, 160, j
    return dict(rows=rows, valid=np.ones(shape[:2], bool),
                y=np.zeros(shape), fm=np.zeros(shape))


def test_median_not_mean_oracle_irregular_and_singleton():
    p = sample(3, 1)
    p["valid"][:] = False
    p["valid"][0, [6, 8, 153]] = True
    p["valid"][1, 100] = True
    p["fm"][:, :, 0] = 99999
    p["fm"][0, [6, 8, 153], 0] = [1, 2, 12]
    p["fm"][1, 100, 0] = 5
    a = p2.analyze(p)
    r = a["window_oracle"]
    assert r["elements"] == 4 and r["decision"] == "descriptive_only"
    assert r["macro_deg"]["corrected"] == 11 / 4
    assert r["macro_deg"]["fm"] == 5
    assert r["macro_deg"]["perfect_shape_at_original_level"] == 5
    assert a["offset_centered_max_error_deg"] < 1e-10
    assert a["mse_hierarchy"]["total_macro_deg2"] == pytest.approx((1 + 4 + 144 + 25) / 4)
    json.dumps(a, allow_nan=False)


def test_common_bias_and_between_users_different_from_pooled():
    p = sample(3)
    p["rows"][2]["user"] = "v"
    p["fm"][:] = 8
    a = p2.analyze(p)["mse_hierarchy"]["macro_deg2"]
    assert a["common_bias"] == 64 and a["between_users"] == 0
    p["fm"][2] = 2
    a = p2.analyze(p)["mse_hierarchy"]["macro_deg2"]
    assert a["common_bias"] == 25 and a["between_users"] == 9
    assert sum(a.values()) == 34


def test_nested_components_reconstruct_irregular_data():
    p = sample(8, 3)
    rng = np.random.default_rng(42)
    p["valid"] = rng.random((8, 160)) > 0.25
    p["fm"] = rng.normal(size=(8, 160, 3))
    for i, row in enumerate(p["rows"]):
        row.update(side=str(i // 4), session=str(i // 2), stem=str(i // 2), start=8000 * i)
    mask = p["valid"][:, 6:154]
    a = p2.analyze(p)["mse_hierarchy"]
    assert a["total_macro_deg2"] == pytest.approx(np.mean(p["fm"][:, 6:154][mask]**2))
    assert min(a["macro_deg2"].values()) >= 0


def test_cross_same_wrist_only_disjoint_session_and_recording():
    p = sample(8)
    p["rows"][6]["session"] = "s2"
    p["rows"][7].update(session="s2", side="right")
    p["fm"][:4] = 5
    p["fm"][4:6] = 7
    p["fm"][6] = 8
    p["fm"][7] = 600
    b = p2.analyze(p)["B"]
    crossed = b["other_session"]["4"]
    same = b["same_session_other_recording"]["4"]
    assert crossed["elements"] == 148 * 2
    assert crossed["macro_deg"]["fm"] == 8
    assert crossed["macro_deg"]["corrected"] == 3
    assert same["elements"] == 148 * 2 * 2
    assert same["macro_deg"]["corrected"] == 2
    assert b["other_session"]["8"]["users"] == 0
    p["fm"][6] = -12
    assert p2.analyze(p)["B"]["other_session"]["4"]["macro_deg"]["corrected"] == 17


def test_same_session_no_calibration_stem_reused_and_no_source_fallback():
    p = sample(7)
    p["rows"][1].update(stem="r0", start=8000)
    p["valid"][0, 7] = False
    for row in p["rows"][2:]:
        row["session"] = "s2"
    b = p2.analyze(p)["B"]
    assert b["other_session"]["2"]["users"] == 0
    assert b["other_session"]["1"]["calibration"][0]["fit_rows"] == [1]
    assert b["same_session_other_recording"]["1"]["calibration"][0]["score_windows"] == 0


def test_prefix_sensitivity_excludes_whole_prefix_and_is_paired():
    p = sample(2, 1)
    p["valid"][1, 6] = False
    p["y"][0, 6] = 10
    p["y"][0, 7:16] = 20
    p["y"][0, 16:] = 30
    p["fm"][0, 16:] = 5
    c = p2.analyze(p)["C"]
    assert c["one"]["elements"] == 147
    assert c["ten"]["elements"] == c["one_matched"]["elements"] == 138
    assert c["ten"]["macro_deg"]["fm"] == 25
    assert c["ten"]["macro_deg"]["corrected"] == 5
    assert c["one_matched"]["macro_deg"]["corrected"] == 15
    assert c["one_matched"]["macro_deg"]["hold"] == 20
    p["valid"][0, 15] = False
    assert p2.analyze(p)["C"]["ten"]["users"] == 0


def test_overlap_and_bad_targets_stop():
    p = sample(2)
    p["rows"][1]["stem"] = "r0"
    with pytest.raises(ValueError, match="overlap"):
        p2.analyze(p)
    p["rows"][1]["start"] = 8000
    p["y"][1, 6] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        p2.analyze(p)


@pytest.mark.parametrize("kind,bounds,expected", [
    ("window", (8, 10), "investigate_level_from_emg"),
    ("window", (10, 11), "uncertain"),
    ("window", (10.01, 11), "translation_insufficient"),
    ("cross4", (8, 10.5), "promising_in_B"),
    ("cross4", (12, 14), "uncertain"),
    ("cross4", (12.01, 14), "far_in_B"),
    ("initial", (8, 10), "promising_in_C"),
    ("initial", (11.01, 12), "far_in_C"),
    ("other", (8, 9), "descriptive_only"),
    ("window", (np.nan, 9), "descriptive_only"),
    ("window", (11, 9), "descriptive_only"),
])
def test_thresholds(kind, bounds, expected):
    bands = dict(corrected=bounds, delta_fm=(-2, -1), delta_hold=(-1, -0.01))
    assert p2.verdict(kind, bands, 15) == expected
    assert p2.verdict(kind, bands, 14) == "descriptive_only"


def test_hold_and_raw_both_matter():
    bands = dict(corrected=(7, 9), delta_fm=(-1, 0), delta_hold=(-1, 0))
    assert p2.verdict("cross4", bands, 15) == "uncertain"
    bands.update(delta_fm=(-1, -0.5))
    assert p2.verdict("initial", bands, 15) == "uncertain"
    assert p2.verdict("initial", {}, 15) == "descriptive_only"

"""Synthetic, CPU-only checks of the offline trajectory input contract."""
import hashlib
import io
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.trajectory_pose import panel as P


def _pin(data):
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def test_hash_and_truncation(tmp_path):
    path = tmp_path / "data.npy"
    pin = _pin(b"abc")
    path.write_bytes(b"abc")
    assert P._verify(path, pin) == pin
    path.write_bytes(b"ab")
    with pytest.raises(ValueError, match="size"):
        P._verify(path, pin)
    path.write_bytes(b"bac")
    with pytest.raises(ValueError, match="SHA256"):
        P._verify(path, pin)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reproduces_np_save_digest_on_strided_crop_and_detects_one_step_shift(dtype):
    x = np.arange(129 * 160 * 2, dtype=np.float32).reshape(129, 160, 2)
    f = io.BytesIO()
    np.save(f, x[:, 6:154].astype(dtype), allow_pickle=False)
    pin = _pin(f.getvalue())
    P._check_npy(x[:, P.CROP], pin, "native", dtype=dtype)
    with pytest.raises(ValueError, match="native"):
        P._check_npy(x[:, 5:153], pin, "native", dtype=dtype)


@pytest.mark.parametrize("defect", ["order", "duplicate", "grid", "mask", "time"])
def test_metadata_and_mask_checks(defect):
    rows = [dict(user="a", stem="s", start=k, n_patches=160, fs=2000) for k in (0, 400)]
    mask = np.ones((2, 160, 2), bool)
    valid_time = np.ones((2, 160), bool)
    manifest = dict(rows=rows, users=["a"])
    assert P._geometry(rows, mask, valid_time, manifest).all()
    if defect == "order":
        rows = rows[::-1]
    if defect == "duplicate":
        rows[1]["start"] = 0
    if defect == "grid":
        rows[1]["start"] = 1
    if defect == "mask":
        mask[0, 159, 1] = False  # outside the common crop
    if defect == "time":
        valid_time[0, 0] = False
    with pytest.raises(ValueError):
        P._geometry(rows, mask, valid_time, manifest)


def test_degrees_once_including_boundaries_and_gaps():
    valid = np.ones((1, 160), bool)
    valid[0, 19] = False
    z = np.full((1, 160, 1), 2, np.float32)
    fm = P._degrees(z, valid, np.array([0.5]), np.array([0.125]))
    rad = np.full((1, 148, 1), 0.75)
    with pytest.raises(ValueError, match="TEMPONet support"):
        P._degrees(rad, valid)
    rad[0, 13] = np.nan
    raw = P._degrees(rad, valid)
    np.testing.assert_allclose(fm[valid], np.rad2deg(0.75))
    np.testing.assert_array_equal(raw[:, 6:154], fm[:, 6:154])
    assert np.isnan(raw[:, :6]).all() and np.isnan(raw[:, 154:]).all()
    assert np.isnan(fm[~valid]).all()
    rad[0, 14] = np.nan
    with pytest.raises(ValueError, match="TEMPONet support"):
        P._degrees(rad, valid)


def _example():
    y = np.full((3, 160, 1), np.nan)
    p = y.copy()
    y[0, [6, 7, 9], 0], p[0, [6, 7, 9], 0] = [-2, 0, 2], [0, 1, 2]
    y[1, 9, 0], p[1, 9, 0] = 12, 8  # singleton enters angular MAE only
    y[2, 6, 0], p[2, 6, 0] = 5, 4  # static
    y[2, 159, 0], p[2, 159, 0] = 0, 100  # outside the crop
    panel = dict(rows=[dict(user="u")] * 3, valid=np.isfinite(y[:, :, 0]), y=y,
                 dynamic=np.array([True, True, False]), **{m: p.copy() for m in P.MODELS})
    row = dict(user="u", dynamic_windows=2, all_windows=3, dynamic_elements=4, all_elements=5)
    for model in P.MODELS:
        row[model + "_all_deg"] = 1.6
        row[model + "_dynamic_deg"] = 1.75
    points = dict(E_dyn=.25, rho=1., r=.25, mae_all_deg=1.6, mae_dynamic_deg=1.75,
                  pooled_mae_all_rad=np.deg2rad(1.6), pooled_mae_dynamic_rad=np.deg2rad(1.75))
    ref = dict(per_user=[row], levels={m: {k: dict(point=v) for k, v in points.items()} for m in P.MODELS})
    sums = dict(centered=.5, vary=2, varp=.5, cov=1)
    acc = dict(centered={m: {"u": dict(sums=sums)} for m in P.MODELS})
    return panel, np.deg2rad([2.]), ref, acc


def test_crop_parity_recomputes_degree_errors_and_standardized_centered_error():
    result = P._parity(*_example())
    for model in P.MODELS:
        assert result[model]["E_dyn"] == pytest.approx(.25)
        assert result[model]["mae_dynamic_deg"] == pytest.approx(1.75)


@pytest.mark.parametrize("defect", ["count", "sd", "mae", "reference", "missing"])
def test_fail_closed_on_historical_mismatch(defect):
    panel, sd, ref, acc = _example()
    if defect == "count":
        ref["per_user"][0]["dynamic_elements"] += 1
    if defect == "sd":
        sd *= 2
    if defect == "mae":
        panel["raw"][2, 6] += 1
    if defect == "reference":
        ref["levels"]["ema"]["rho"]["point"] -= .05
    if defect == "missing":
        panel["fm"][0, 9] = np.nan
    with pytest.raises(ValueError):
        P._parity(panel, sd, ref, acc)

"""Oracles on frozen CE19 metadata and synthetic time series. No real signals."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.delta19 import analyze as a
from scripts.delta19 import analysis_events as events


PIN = (Path(__file__).resolve().parents[2] /
       "results/infra/contrastive_targets_20261118/evaluation_19618_20261216" /
       "pose_execution_20261216/control/C0-pose/metadata/val.npz.provenance.json")


def test_version_and_support_are_historical():
    old = json.loads(PIN.read_text())
    assert old["config"]["checkpoint"] == a.CK_PATHS["C0"]
    assert old["checkpoint_sha256"] == a.CHECKPOINTS["C0"]
    assert "checkpoint_step" not in old["config"]
    assert old["targets"] == dict(metadata=a.META, central_mask=a.CENTRAL, arrays=a.ARRAYS)
    assert (old["n_windows"], old["n_users"], old["n_recordings"]) == (a.N, 15, 1950)
    _, info = a._bootstrap(list(range(15)))
    assert info["sha256"] == "e22f0e59a61db86368251496547f7c4708f3be55545773a3156fe5980f68021e"


@pytest.fixture
def paired(tmp_path, monkeypatch):
    # Real control schema; shorten only the number of records and replace
    # their cryptographic pins by those of a fully controlled paired sample.
    old = json.loads(PIN.read_text())
    n = 15
    meta = [dict(user=str(i), session="u", stage="s", side="left", recording=i,
                 stem="r", fs=2000., start=400, n_patches=160) for i in range(n)]
    y = np.broadcast_to(np.clip(np.arange(160.)-50, 0, 10)[None, :, None], (n, 160, 20)).astype("f4")
    mask = np.ones_like(y, bool)
    sd = np.full((n, 20), np.deg2rad(3.), dtype="f4")
    pv = np.full(n, a.THRESHOLD, dtype="f4")
    monkeypatch.setattr(a, "N", n)
    monkeypatch.setattr(a, "META", a._metadata_hash(meta))
    monkeypatch.setattr(a, "ARRAYS", a._array_hash(y, mask, sd, pv))
    monkeypatch.setattr(a, "CENTRAL", a._array_hash(mask[:, 6:154]))
    monkeypatch.setattr(a, "SUPPORT", {"valid_elements": n*148*20, "centered_windows": n,
                                       "core_true": n*20, "main_n": n*20})
    # Intentional object in lat would break allow_pickle=False if accessed.
    data = dict(target=y, mask=mask, std=sd, pose_var=pv, lat=np.array([None], object), has_head=True,
                dim=384, n_recordings=1950, config_json=json.dumps(old["config"]), meta_json=json.dumps(meta))
    c0, delta = tmp_path / "c0.npz", tmp_path / "delta.npz"
    np.savez(c0, **data, pred=0.5*y)
    delta_data = dict(data, pred=y+2, key_time_valid=np.ones((n, 160), bool),
                      config_json=json.dumps(dict(old["config"], checkpoint=a.CK_PATHS["DELTA"])))
    np.savez(delta, **delta_data)
    return c0, delta, delta_data


def test_end_to_end_and_strict_output(paired):
    c0, delta, _ = paired
    out = a.analyze(c0, delta)
    json.dumps(out, allow_nan=False)
    assert out["status"] == "descriptive_only"
    r, d = (out["levels"][m] for m in ("C0", "DELTA"))
    assert r["E_dyn"]["point"] == pytest.approx(.25)
    assert r["rho"]["point"] == pytest.approx(1.)
    assert r["amplitude_term"]["point"] == pytest.approx(.25)
    assert d["E_dyn"]["point"] == pytest.approx(0.)
    assert d["mae_deg"]["point"] == pytest.approx(6.)
    assert d["rest_pred_rms_deg"]["point"] == pytest.approx(0.)
    assert d["moving_level_mae_deg"]["point"] == pytest.approx(6.)
    assert d["false_pct"]["point"] == 0.
    assert out["E_dyn_reduction_pct"]["ci95"] == pytest.approx([100., 100.])
    assert out["delta_minus_c0"]["E_dyn"]["point"] == pytest.approx(-.25)
    assert out["total_sums"]["DELTA"]["core_missed"] == 0
    assert len(out["joint_sums_by_user"]["0"]["DELTA"]) == 20
    assert r["main_sync_pct"]["point"] == pytest.approx(50.)
    assert d["main_mae_max_deg"]["point"] == pytest.approx(6.)
    assert d["main_bias_min_deg"]["point"] == pytest.approx(6.)
    assert d["main_max_lag_ms"]["undefined_draws"] == 2000
    assert d["main_max_lag_ms"]["ci95"] is None
    with pytest.raises(ValueError, match="teacher"):
        a.analyze(delta, c0)


@pytest.mark.parametrize("change", ["target", "std", "mask", "pose_var", "pred", "keys", "order", "which",
                                  "checkpoint_step", "checkpoint_sha256", "pose_stats_sha256", "has_head", "dim"])
def test_mismatch_refused_before_scoring(paired, change):
    c0, delta, data = paired
    if change == "keys":
        data["key_time_valid"][0, -1] = False
    elif change == "order":
        data["meta_json"] = json.dumps(json.loads(data["meta_json"])[::-1])
    elif change == "pred":
        data["pred"][3, 10, 4] = np.nan
    elif change == "mask":
        data["mask"][0, 1, :] = False
    elif change in ("target", "std", "pose_var"):
        data[change].flat[0] += 1
    elif change in ("dim", "has_head"):
        data[change] = 0
    else:
        data["config_json"] = json.dumps({**json.loads(data["config_json"]), change: "wrong"})
    np.savez(delta, **data)
    with pytest.raises(ValueError):
        a.analyze(c0, delta)


def test_crop_short_validity_and_motion_filter():
    y = np.arange(4*160*3, dtype=float).reshape(4, 160, 3)
    p = y * 2
    valid = np.ones((4, 160), dtype=bool)
    valid[0, 6:153] = False
    valid[1, 7:153] = False
    p[2, :6] = p[2, 154:] = 40000
    p[3] = 99999
    s = a._pose(y, p, valid, np.array([True, True, True, False]))
    assert (s["dynamic_windows"], s["centered_windows"], s["centered_elements"]) == (3, 2, 450)
    assert s["sse"] == s["vary"] > 0
    assert s["valid_elements"] == (1+2+148+148)*3


def test_stability_invariant_to_offset_and_rest_blocks_only():
    y = np.zeros((1, 160, 1))
    p = y.copy()
    p[0, 6:16, 0] = [3., 7.]*5
    p[0, 146:] = -1e5
    mask = np.ones((1, 160), bool)
    mask[0, 16] = False
    s = a._blocks(y, p, mask)
    assert s["rest_n"] == 13 and s["moving_n"] == 0
    assert s["rest_abs_bias"] == 5.
    assert s["rest_pred_ss"] == 40.


@pytest.mark.parametrize("dt", [-11, -10, -1, 0, 1, 10, 11])
def test_main_core_sign_lag_and_gaps(dt):
    def ramp(k):
        return np.clip(np.arange(160.)-k, 0, 10)[None, :, None]*3.
    y, p = ramp(50), ramp(50+dt)
    mask = np.ones((1, 160), dtype=bool)
    row = dict(zip(a.EVENT_FIELDS, events.core_counts(y, p, mask)[0]))
    assert row["true"] == row["pred"] == 1
    assert row["matched"] == int(abs(dt) <= 10)
    assert row["false"] == int(abs(dt) > 10)
    assert row["lag_ms"] == (25*dt if abs(dt) <= 10 else 0)
    assert events.core_counts(y, -p, mask)[0, 8] == 1
    mask[0, 51] = False
    assert events.core_counts(y, p, mask)[0, 0] == 0


def test_search_support_and_monotone_assignment():
    assert events.zone(20, 6, 154) != 0
    assert events.zone(21, 6, 154) == events.zone(138, 6, 154) == 0
    assert events.zone(139, 6, 154) != 0
    t, p = events.match(np.array([10, 20]), np.ones(2), np.array([19, 30]), np.ones(2), 10)
    assert t.tolist() == p.tolist() == [0, 1]
    t, _ = events.match(np.array([10, 20]), np.ones(2), np.array([19]), np.ones(1), 10)
    assert t.tolist() == [-1, 0]


def test_monte_carlo_ranks_and_no_dropped_draws():
    s = np.arange(2001.)**2
    out = a._interval(s)
    assert out["ci95"] == pytest.approx(np.percentile(s[1:], [2.5, 97.5]))
    assert out["mc_error"] == [(58**2-44**2)/2, (1958**2-1944**2)/2]
    s[500] = np.nan
    out = a._interval(s)
    assert out == {"point": 0., "undefined_draws": 1, "ci95": None, "mc_error": None}


def test_drop_overlapping_windows_without_using_labels():
    rows = [dict(user="u", stem="a", start=t) for t in (400, 0, 8000, 8400, 16000)]
    assert events.nonoverlap(rows).tolist() == [1, 2, 4]
